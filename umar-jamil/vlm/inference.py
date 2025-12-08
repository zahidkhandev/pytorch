"""
================================================================================
PALIGEMMA INFERENCE SCRIPT
================================================================================

This script runs inference with a trained PaliGemma model to generate text
responses based on an image and text prompt.

WHAT IT DOES:
1. Loads a pre-trained PaliGemma model from HuggingFace
2. Processes an input image and text prompt
3. Generates text tokens autoregressively (one at a time)
4. Decodes and displays the generated response

USAGE EXAMPLE:

python inference.py \
    --model_path="google/paligemma-3b-pt-224" \
    --prompt="What is in this image?" \
    --image_file_path="cat.jpg" \
    --max_tokens_to_generate=100 \
    --temperature=0.8 \
    --top_p=0.9 \
    --do_sample=True

GENERATION STRATEGIES:

1. Greedy Decoding (do_sample=False):
   - Always picks the highest probability token
   - Deterministic (same output every time)
   - Safe but potentially repetitive

2. Sampling (do_sample=True):
   - Samples from probability distribution
   - Controlled by temperature and top_p
   - More diverse and creative outputs

TEMPERATURE:
- Low (0.1-0.5): Conservative, focused, deterministic
- Medium (0.6-0.9): Balanced creativity and coherence
- High (1.0+): Very creative, potentially chaotic

TOP-P (Nucleus Sampling):
- Only sample from top P% of probability mass
- 0.9 = top 90% of probability (good default)
- Prevents sampling very unlikely tokens

Author: Based on PaliGemma implementation
================================================================================
"""

from typing import Tuple

import fire
import torch
from modeling_gemma import KVCache, PaliGemmaForConditionalGeneration
from PIL import Image
from processing_paligemma import PaliGemmaProcessor
from utils import load_hf_model

# ============================================================================
# HELPER FUNCTIONS: PREPARING INPUTS
# ============================================================================


def move_inputs_to_device(model_inputs: dict, device: str) -> dict:
    """
    Move all tensors in the input dictionary to the specified device.

    This is necessary because:
    - Model weights are on GPU/CPU
    - Input tensors must be on the same device
    - PyTorch doesn't allow operations between CPU and GPU tensors

    Args:
        model_inputs: Dictionary containing input tensors
                     Keys: 'input_ids', 'attention_mask', 'pixel_values'
                     Values: PyTorch tensors on CPU

        device: Target device ('cuda', 'mps', or 'cpu')

    Returns:
        Dictionary with all tensors moved to target device

    EXAMPLE:

    Input (CPU):
    {
        'input_ids': tensor([[256000, 256000, ...]], device='cpu'),
        'pixel_values': tensor([[...]], device='cpu'),
        'attention_mask': tensor([[1, 1, ...]], device='cpu')
    }

    Output (GPU):
    {
        'input_ids': tensor([[256000, 256000, ...]], device='cuda:0'),
        'pixel_values': tensor([[...]], device='cuda:0'),
        'attention_mask': tensor([[1, 1, ...]], device='cuda:0')
    }

    WHY NECESSARY?

    PyTorch error if devices don't match:
    >>> model_on_gpu(input_on_cpu)
    RuntimeError: Expected all tensors to be on the same device

    Solution:
    >>> model_on_gpu(input_on_gpu)  # ✓ Works!
    """

    # Move each tensor to the target device
    # Dictionary comprehension: {key: tensor.to(device) for each item}
    #
    # .to(device) creates a copy on the target device if needed
    # If already on target device, returns the same tensor (no copy)
    #
    # EXAMPLE:
    # Before: {'input_ids': tensor on CPU, 'pixel_values': tensor on CPU}
    # After: {'input_ids': tensor on CUDA, 'pixel_values': tensor on CUDA}
    model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

    return model_inputs


def get_model_inputs(
    processor: PaliGemmaProcessor, prompt: str, image_file_path: str, device: str
) -> dict:
    """
    Load and preprocess an image and prompt for the model.

    This function orchestrates the complete preprocessing pipeline:
    1. Load image from disk
    2. Format prompt with image tokens
    3. Tokenize text
    4. Process image (resize, normalize, etc.)
    5. Move everything to the correct device

    Args:
        processor: PaliGemmaProcessor for image and text preprocessing
        prompt: User's text prompt
               EXAMPLE: "What is in this image?"
        image_file_path: Path to image file
                        EXAMPLE: "./images/cat.jpg"
        device: Device to move tensors to ('cuda', 'mps', 'cpu')

    Returns:
        Dictionary containing:
        {
            'input_ids': Token IDs [1, Seq_Len],
            'attention_mask': Attention mask [1, Seq_Len],
            'pixel_values': Preprocessed image [1, 3, 224, 224]
        }

    COMPLETE EXAMPLE:

    Input:
        prompt = "describe"
        image_file_path = "cat.jpg"
        device = "cuda"

    Step 1: Load image
        image = PIL.Image (RGB, any size)

    Step 2: Process through PaliGemmaProcessor
        - Image: Resize → Normalize → [1, 3, 224, 224]
        - Text: Format → Tokenize → [1, 267] (256 image + text tokens)

    Step 3: Move to GPU
        All tensors → CUDA device

    Output:
        {
            'input_ids': tensor([[256000, 256000, ..., 2, 8453, 13]], device='cuda:0'),
            'attention_mask': tensor([[1, 1, ..., 1]], device='cuda:0'),
            'pixel_values': tensor([[[[...]]]], device='cuda:0')
        }

    ERROR HANDLING:

    FileNotFoundError:
        If image_file_path doesn't exist
        Solution: Check file path and permissions

    RuntimeError (CUDA):
        If CUDA out of memory
        Solution: Use smaller batch size or CPU
    """

    # Load the image from disk
    #
    # PIL.Image.open() loads the image file
    # Supports: JPEG, PNG, BMP, GIF, TIFF, etc.
    #
    # Returns: PIL.Image object (not yet a tensor)
    # Mode: Usually 'RGB' (3 channels)
    # Size: Original image dimensions (e.g., 4000×3000)
    #
    # EXAMPLE:
    # image_file_path = "cat.jpg" (3000×2000 JPEG)
    # image = <PIL.Image.Image image mode=RGB size=3000x2000>
    image = Image.open(image_file_path)

    # Wrap in lists for batch processing
    #
    # WHY LISTS?
    # The processor expects batches (multiple images/prompts)
    # Even for single image, we need batch format
    #
    # EXAMPLE:
    # Single item:
    #   images = [<PIL.Image>]
    #   prompts = ["What is in this image?"]
    #
    # Multiple items:
    #   images = [<PIL.Image1>, <PIL.Image2>, <PIL.Image3>]
    #   prompts = ["describe", "count objects", "what color?"]
    images = [image]
    prompts = [prompt]

    # Process through PaliGemmaProcessor
    #
    # This calls processor.__call__(text=..., images=...)
    #
    # WHAT HAPPENS INSIDE:
    #
    # 1. IMAGE PROCESSING:
    #    PIL.Image → Resize to 224×224
    #              → Convert to numpy
    #              → Rescale to [0, 1]
    #              → Normalize to [-1, 1]
    #              → Transpose to [C, H, W]
    #              → Stack to [1, 3, 224, 224]
    #              → Convert to tensor
    #
    # 2. TEXT PROCESSING:
    #    "describe" → Add image tokens: "<image>×256<bos>describe\n"
    #              → Tokenize: [256000, 256000, ..., 2, 8453, 13]
    #              → Create attention mask: [1, 1, ..., 1]
    #              → Convert to tensors
    #
    # OUTPUT:
    # {
    #     'pixel_values': [1, 3, 224, 224],
    #     'input_ids': [1, 267],
    #     'attention_mask': [1, 267]
    # }
    model_inputs = processor(text=prompts, images=images)

    # Move all tensors to the target device
    #
    # Processor returns CPU tensors by default
    # We need to move them to GPU (if using CUDA) for inference
    #
    # BEFORE:
    # All tensors on CPU (device='cpu')
    #
    # AFTER:
    # All tensors on target device (device='cuda:0' or 'mps' or 'cpu')
    model_inputs = move_inputs_to_device(model_inputs, device)

    return model_inputs


# ============================================================================
# SAMPLING FUNCTIONS: CHOOSING NEXT TOKENS
# ============================================================================


def _sample_top_p(probs: torch.Tensor, p: float) -> torch.Tensor:
    """
    Sample from the top-p (nucleus) distribution.

    Top-p sampling is a better alternative to top-k sampling:
    - Dynamically adjusts the number of tokens considered
    - Focuses on the smallest set of tokens whose cumulative probability ≥ p
    - Prevents sampling very unlikely tokens (reduces nonsense)

    ALGORITHM:
    1. Sort tokens by probability (highest first)
    2. Compute cumulative probability
    3. Find cutoff where cumsum exceeds p
    4. Zero out probabilities below cutoff
    5. Renormalize remaining probabilities
    6. Sample from the filtered distribution

    Args:
        probs: Probability distribution over vocabulary
              Shape: [Batch, Vocab_Size]
              EXAMPLE: [1, 257152]
              Values: Probabilities (sum to 1.0 per row)

        p: Probability threshold (nucleus size)
          EXAMPLE: 0.9 = top 90% of probability mass
          Common values: 0.9, 0.95

    Returns:
        Sampled token indices
        Shape: [Batch, 1]
        EXAMPLE: [[42567]] (one token per batch item)

    VISUAL EXAMPLE:

    Original probabilities (sorted):
    Token:  "cat"  "dog"  "the"  "a"   "is"  "on"  ...  "zebra"
    Prob:   0.3    0.25   0.2    0.1   0.05  0.04  ...  0.0001

    Cumulative sum:
    Cumsum: 0.3    0.55   0.75   0.85  0.90  0.94  ...  1.0
                                        ↑ p=0.9

    After filtering (p=0.9):
    Token:  "cat"  "dog"  "the"  "a"   "is"  <zero> ... <zero>
    Prob:   0.3    0.25   0.2    0.1   0.05  0.0    ... 0.0

    After renormalization:
    Prob:   0.33   0.28   0.22   0.11  0.06  0.0    ... 0.0
                                        (sum = 1.0)

    Sample from this filtered distribution
    Result: One of {"cat", "dog", "the", "a", "is"}

    WHY TOP-P IS BETTER THAN TOP-K:

    Top-K (fixed number):
    - Always samples from exactly K tokens
    - K=50: Might include nonsense if top tokens are very confident
    - K=50: Might exclude good options if probabilities are spread out

    Top-P (dynamic):
    - Adapts to the probability distribution
    - Confident model: Samples from fewer tokens
    - Uncertain model: Samples from more tokens
    - More natural and flexible!

    COMPARISON EXAMPLE:

    Scenario 1: Model is very confident
    Probs: [0.8, 0.15, 0.03, 0.01, 0.005, ...]
    - Top-K=5: Samples from 5 tokens (including 0.005!)
    - Top-P=0.9: Samples from 2 tokens (0.8 + 0.15 = 0.95 > 0.9) ✓ Better

    Scenario 2: Model is uncertain
    Probs: [0.1, 0.09, 0.08, 0.07, 0.06, 0.05, ...]
    - Top-K=5: Samples from 5 tokens (0.4 total, ignores 0.6!)
    - Top-P=0.9: Samples from ~15 tokens until 0.9 cumsum ✓ Better
    """

    # Sort probabilities in descending order
    #
    # probs: [Batch, Vocab_Size] with arbitrary order
    # probs_sort: [Batch, Vocab_Size] sorted high to low
    # probs_idx: [Batch, Vocab_Size] original indices
    #
    # EXAMPLE:
    # probs =      [0.1,  0.3,  0.05, 0.2,  0.25, ...]
    # probs_sort = [0.3,  0.25, 0.2,  0.1,  0.05, ...]
    # probs_idx =  [1,    4,    3,    0,    2,    ...]
    #               ↑     ↑     ↑     ↑     ↑
    #           "dog" "the" "a"  "cat" "is"
    #
    # This tells us:
    # - 0.3 was originally at index 1
    # - 0.25 was originally at index 4
    # - etc.
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)

    # Compute cumulative sum of sorted probabilities
    #
    # probs_sort: [0.3, 0.25, 0.2, 0.1, 0.05, ...]
    # probs_sum:  [0.3, 0.55, 0.75, 0.85, 0.90, ...]
    #                                      ↑ exceeds p=0.9
    #
    # cumsum calculates running total:
    # Position 0: 0.3
    # Position 1: 0.3 + 0.25 = 0.55
    # Position 2: 0.55 + 0.2 = 0.75
    # Position 3: 0.75 + 0.1 = 0.85
    # Position 4: 0.85 + 0.05 = 0.90 ← First position ≥ 0.9
    probs_sum = torch.cumsum(probs_sort, dim=-1)

    # Create mask for tokens to exclude
    #
    # We want to keep tokens where cumsum ≤ p
    # But we subtract probs_sort first to shift the threshold
    #
    # WHY SUBTRACT probs_sort?
    # We want to INCLUDE the token that pushes us over p
    # Without subtraction: mask = (cumsum > p)
    #   Would exclude the token at position 4 (cumsum = 0.90)
    # With subtraction: mask = (cumsum - prob > p)
    #   Includes token at position 4 (0.90 - 0.05 = 0.85 < 0.9) ✓
    #
    # EXAMPLE with p=0.9:
    # probs_sort: [0.3,  0.25, 0.2,  0.1,  0.05, 0.04, ...]
    # probs_sum:  [0.3,  0.55, 0.75, 0.85, 0.90, 0.94, ...]
    #
    # probs_sum - probs_sort:
    #             [0.0,  0.3,  0.55, 0.75, 0.85, 0.90, ...]
    #
    # mask = (above > 0.9):
    #             [F,    F,    F,    F,    F,    T,    ...]
    #                                            ↑
    #                                   exclude from here
    #
    # INTERPRETATION:
    # - Keep: "cat", "dog", "the", "a", "is" (cumsum up to 0.90)
    # - Exclude: "on" and beyond (cumsum would exceed 0.9)
    mask = probs_sum - probs_sort > p

    # Zero out probabilities of excluded tokens
    #
    # probs_sort before:
    # [0.3, 0.25, 0.2, 0.1, 0.05, 0.04, 0.03, ...]
    #
    # mask:
    # [F,   F,    F,   F,   F,    T,    T,    ...]
    #
    # probs_sort after:
    # [0.3, 0.25, 0.2, 0.1, 0.05, 0.0,  0.0,  ...]
    #
    # All tokens beyond the nucleus are zeroed out
    # They won't be sampled from
    probs_sort[mask] = 0.0

    # Renormalize so probabilities sum to 1
    #
    # Before:
    # [0.3, 0.25, 0.2, 0.1, 0.05, 0.0, ...]
    # Sum = 0.9 (not 1.0!)
    #
    # After division by 0.9:
    # [0.33, 0.28, 0.22, 0.11, 0.06, 0.0, ...]
    # Sum = 1.0 ✓
    #
    # .div_(): In-place division
    # .sum(dim=-1, keepdim=True): Sum per row, keep dimension
    #
    # EXAMPLE:
    # [0.3, 0.25, 0.2, 0.1, 0.05] / 0.9
    # = [0.333, 0.278, 0.222, 0.111, 0.056]
    #
    # Now we have a valid probability distribution!
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))

    # Sample a token from the filtered distribution
    #
    # torch.multinomial():
    # - Samples from categorical distribution
    # - Each token has probability probs_sort[i]
    # - num_samples=1: Sample one token per batch item
    #
    # EXAMPLE:
    # probs_sort = [0.333, 0.278, 0.222, 0.111, 0.056, 0.0, ...]
    #
    # Possible outcomes:
    # - Token 0 with 33.3% chance → "cat"
    # - Token 1 with 27.8% chance → "dog"
    # - Token 2 with 22.2% chance → "the"
    # - Token 3 with 11.1% chance → "a"
    # - Token 4 with 5.6% chance → "is"
    # - Token 5+ with 0% chance (excluded)
    #
    # Sample result: Index in the sorted distribution
    # EXAMPLE: next_token = [[1]] (sampled token at position 1)
    next_token = torch.multinomial(probs_sort, num_samples=1)

    # Map back to original vocabulary indices
    #
    # next_token: Index in sorted distribution (e.g., 1)
    # probs_idx: Mapping to original indices
    #
    # torch.gather():
    # - Gathers values along a dimension
    # - dim=-1: Last dimension (vocabulary)
    # - index=next_token: Which position to gather from
    #
    # EXAMPLE:
    # next_token = [[1]] (position 1 in sorted)
    # probs_idx = [[1, 4, 3, 0, 2, ...]]
    #               ↑  ↑
    #           pos 0  pos 1
    #
    # gather at position 1:
    # result = [[4]] (original index 4 in vocabulary)
    #
    # This is the actual token ID to use!
    next_token = torch.gather(probs_idx, -1, next_token)

    # Return the sampled token ID
    # Shape: [Batch, 1]
    # EXAMPLE: [[4]] means token ID 4 in original vocabulary
    return next_token


# ============================================================================
# MAIN INFERENCE FUNCTION
# ============================================================================


def test_inference(
    model: PaliGemmaForConditionalGeneration,
    processor: PaliGemmaProcessor,
    device: str,
    prompt: str,
    image_file_path: str,
    max_tokens_to_generate: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
):
    """
    Run inference to generate a text response for an image and prompt.

    This implements AUTOREGRESSIVE GENERATION:
    - Start with prompt + image
    - Generate one token at a time
    - Append each token to input
    - Repeat until stop token or max length

    Args:
        model: Trained PaliGemma model
        processor: Preprocessor for image and text
        device: Device to run on ('cuda', 'mps', 'cpu')
        prompt: Text prompt
               EXAMPLE: "What is in this image?"
        image_file_path: Path to image
                        EXAMPLE: "./images/cat.jpg"
        max_tokens_to_generate: Maximum number of tokens to generate
                               EXAMPLE: 100
        temperature: Sampling temperature (higher = more random)
                    EXAMPLE: 0.8
                    Range: (0, ∞), typical: [0.5, 1.0]
        top_p: Nucleus sampling threshold
              EXAMPLE: 0.9 (top 90% of probability mass)
        do_sample: Whether to sample (True) or use greedy (False)

    GENERATION STRATEGIES:

    1. Greedy Decoding (do_sample=False):
       - Always pick highest probability token
       - Deterministic (same output every time)
       - Fast but can be repetitive
       - Good for factual questions

    2. Sampling (do_sample=True):
       - Sample from probability distribution
       - Controlled by temperature and top_p
       - More diverse outputs
       - Good for creative tasks

    COMPLETE EXAMPLE:

    Input:
        prompt = "describe"
        image = cat.jpg
        max_tokens = 5
        do_sample = False (greedy)

    Generation loop:

    Iteration 1:
        Input: "<image>×256<bos>describe\n"
        Output logits: [0.1, 0.5, 2.3, 0.8, ...]
        Token: 2 ("a")

    Iteration 2:
        Input: "<image>×256<bos>describe\n a"
        Output logits: [1.2, 0.3, 0.9, 2.1, ...]
        Token: 3 ("cat")

    Iteration 3:
        Input: "<image>×256<bos>describe\n a cat"
        Output logits: [0.5, 1.8, 0.2, 0.4, ...]
        Token: 1 ("sitting")

    Iteration 4:
        Input: "<image>×256<bos>describe\n a cat sitting"
        Output logits: [1.5, 0.7, 0.3, 1.1, ...]
        Token: 0 ("on")

    Iteration 5:
        Input: "<image>×256<bos>describe\n a cat sitting on"
        Output logits: [2.0, 0.5, 0.2, 0.1, ...]
        Token: 0 ("mat")

    Final output: "a cat sitting on mat"

    KV-CACHE OPTIMIZATION:

    Without cache:
        - Recompute attention for all previous tokens every iteration
        - Very slow for long sequences
        - O(n²) complexity

    With cache:
        - Store key/value states from previous tokens
        - Only compute attention for new token
        - Much faster!
        - O(n) complexity
    """

    # Get preprocessed inputs
    #
    # This loads the image, formats the prompt, and creates:
    # - input_ids: Token IDs [1, Seq_Len]
    # - attention_mask: Mask [1, Seq_Len]
    # - pixel_values: Image [1, 3, 224, 224]
    #
    # All on the correct device (GPU if available)
    model_inputs = get_model_inputs(processor, prompt, image_file_path, device)

    # Extract components
    input_ids = model_inputs["input_ids"]  # [1, Seq_Len]
    attention_mask = model_inputs["attention_mask"]  # [1, Seq_Len]
    pixel_values = model_inputs["pixel_values"]  # [1, 3, 224, 224]

    # Initialize KV-Cache for efficient generation
    #
    # KV-Cache stores attention keys and values from previous tokens
    # This avoids recomputing them at each generation step
    #
    # Initially empty, will be populated during first forward pass
    kv_cache = KVCache()

    # Get the stop token (end of sequence)
    #
    # When the model generates this token, we stop generating
    # Common values:
    # - GPT: <|endoftext|>
    # - Gemma: </s> or <eos>
    # - Token ID: e.g., 1 or 2
    #
    # EXAMPLE:
    # If tokenizer.eos_token_id = 2
    # stop_token = 2
    # When next_token == 2, we break the loop
    stop_token = processor.tokenizer.eos_token_id

    # List to collect generated tokens
    # Each iteration adds one token
    #
    # EXAMPLE after 5 iterations:
    # generated_tokens = [
    #     tensor([42]),    # "a"
    #     tensor([1234]),  # "cat"
    #     tensor([5678]),  # "sitting"
    #     tensor([9012]),  # "on"
    #     tensor([3456]),  # "mat"
    # ]
    generated_tokens = []

    # Generation loop: Generate one token at a time
    #
    # AUTOREGRESSIVE GENERATION:
    # Each iteration:
    # 1. Pass current sequence through model
    # 2. Get logits for next token
    # 3. Sample or pick highest probability token
    # 4. Append token to sequence
    # 5. Repeat
    #
    # EXAMPLE:
    # Iteration 1: "describe" → generate "a"
    # Iteration 2: "describe a" → generate "cat"
    # Iteration 3: "describe a cat" → generate "sitting"
    # ...
    for _ in range(max_tokens_to_generate):
        # ====================================================================
        # FORWARD PASS: GET MODEL PREDICTIONS
        # ====================================================================

        # Run model to get logits for next token
        #
        # First iteration:
        #   input_ids: [1, 267] (full prompt with image tokens)
        #   pixel_values: [1, 3, 224, 224] (image)
        #   kv_cache: Empty
        #
        # Subsequent iterations:
        #   input_ids: [1, 1] (just the last generated token)
        #   pixel_values: [1, 3, 224, 224] (same image)
        #   kv_cache: Contains keys/values from all previous tokens
        #
        # WHY PASS ONLY LAST TOKEN?
        # Because kv_cache contains all previous information
        # We only need to process the new token
        # This is the key optimization that makes generation fast!
        #
        # Output:
        #   logits: [1, Seq_Len, Vocab_Size]
        #   kv_cache: Updated with new token's keys/values
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )

        # Update kv_cache with newly computed keys/values
        #
        # The cache now contains information from:
        # - All 256 image tokens
        # - All prompt tokens
        # - All previously generated tokens
        # - The current token (just processed)
        #
        # Next iteration, we won't need to recompute these!
        kv_cache = outputs["kv_cache"]

        # Extract logits for the last position
        #
        # outputs["logits"]: [1, Seq_Len, Vocab_Size]
        # For first iteration: [1, 267, 257152]
        # For subsequent: [1, 1, 257152]
        #
        # [:, -1, :] selects the last token position
        # Result: [1, 257152] (logits for next token prediction)
        #
        # EXAMPLE:
        # logits[0, -1, :] = [0.1, 0.5, 2.3, 0.8, ..., 0.2]
        # These are raw scores (not probabilities yet)
        next_token_logits = outputs["logits"][:, -1, :]

        # ====================================================================
        # TOKEN SELECTION: SAMPLE OR GREEDY
        # ====================================================================

        if do_sample:
            # SAMPLING STRATEGY
            #
            # More diverse and creative outputs
            # Controlled by temperature and top_p

            # Apply temperature scaling
            #
            # Temperature controls randomness:
            # - Low temp (0.1): Almost deterministic (peaks emphasized)
            # - Medium temp (0.8): Balanced creativity
            # - High temp (2.0): Very random (flatter distribution)
            #
            # EXAMPLE:
            # Original logits: [1.0, 2.0, 3.0, 4.0]
            #
            # Temperature = 0.5 (more peaked):
            #   logits/temp = [2.0, 4.0, 6.0, 8.0]
            #   After softmax: [0.002, 0.018, 0.119, 0.861]
            #   Very confident! (86% on highest)
            #
            # Temperature = 1.0 (unchanged):
            #   logits/temp = [1.0, 2.0, 3.0, 4.0]
            #   After softmax: [0.032, 0.087, 0.236, 0.643]
            #   Balanced
            #
            # Temperature = 2.0 (flatter):
            #   logits/temp = [0.5, 1.0, 1.5, 2.0]
            #   After softmax: [0.084, 0.153, 0.279, 0.506]
            #   More spread out, less confident
            #
            # Convert to probabilities with temperature scaling
            next_token_logits = torch.softmax(next_token_logits / temperature, dim=-1)

            # Apply top-p (nucleus) sampling
            #
            # Only sample from top p% of probability mass
            # Prevents sampling very unlikely tokens
            #
            # EXAMPLE with p=0.9:
            # Probs: [0.5, 0.3, 0.1, 0.05, 0.03, 0.02, ...]
            # Cumsum: [0.5, 0.8, 0.9, 0.95, 0.98, 1.0, ...]
            #                       ↑ cutoff at 0.9
            # Sample from: [0.5, 0.3, 0.1] only
            #
            # Result: One of the top tokens, sampled randomly
            next_token = _sample_top_p(next_token_logits, top_p)
        else:
            # GREEDY STRATEGY
            #
            # Always pick the highest probability token
            # Deterministic (same output every time)
            #
            # EXAMPLE:
            # logits: [0.1, 0.5, 2.3, 0.8, ..., 0.2]
            #                    ↑ highest
            #
            # argmax returns: 2 (index of highest logit)
            #
            # keepdim=True: Keep dimension [1, 1] instead of [1]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        # Verify shape is correct
        #
        # next_token should be [Batch=1, Seq=1]
        # Single token for single batch item
        #
        # If assertion fails, there's a bug in sampling logic
        assert next_token.size() == (1, 1), (
            f"Expected next_token shape (1, 1), got {next_token.size()}"
        )

        # Remove batch dimension for easier handling
        #
        # Before: [[42]] (shape [1, 1])
        # After: [42] (shape [1])
        #
        # This makes it easier to work with in the list
        next_token = next_token.squeeze(0)

        # Add generated token to our list
        #
        # EXAMPLE after 3 iterations:
        # generated_tokens = [
        #     tensor([42]),    # "a"
        #     tensor([1234]),  # "cat"
        #     tensor([5678]),  # "sitting"
        # ]
        generated_tokens.append(next_token)

        # ====================================================================
        # CHECK FOR STOP CONDITION
        # ====================================================================

        # Check if we generated the stop token
        #
        # .item() converts single-element tensor to Python scalar
        #
        # EXAMPLE:
        # next_token = tensor([2])
        # next_token.item() = 2
        # If stop_token = 2, we break
        #
        # This indicates the model thinks it's done generating
        if next_token.item() == stop_token:
            break

        # ====================================================================
        # PREPARE FOR NEXT ITERATION
        # ====================================================================

        # Update input_ids with the new token
        #
        # For next iteration, we only pass the newly generated token
        # (because kv_cache contains all previous tokens)
        #
        # .unsqueeze(-1) adds sequence dimension back
        #
        # Before: [42] (shape [1])
        # After: [[42]] (shape [1, 1])
        #
        # This becomes the input_ids for the next forward pass
        input_ids = next_token.unsqueeze(-1)

        # Extend attention mask for the new token
        #
        # attention_mask tracks which positions are valid (not padding)
        # We append a 1 to indicate the new token is valid
        #
        # EXAMPLE:
        # Iteration 1: attention_mask = [[1, 1, 1, ..., 1]] (267 ones)
        # Iteration 2: attention_mask = [[1, 1, 1, ..., 1, 1]] (268 ones)
        # Iteration 3: attention_mask = [[1, 1, 1, ..., 1, 1, 1]] (269 ones)
        #
        # torch.ones((1, 1)): Creates [[1]] on same device
        # torch.cat: Concatenates along sequence dimension
        #
        # SHAPE EVOLUTION:
        # [1, 267] + [1, 1] → [1, 268]
        # [1, 268] + [1, 1] → [1, 269]
        # etc.
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), device=input_ids.device)], dim=-1
        )

        # Set pixel_values to None for subsequent iterations
        #
        # WHY?
        # - Image only needs to be processed once (first iteration)
        # - Vision encoder output is cached
        # - Subsequent iterations only process new text tokens
        # - Setting to None saves memory and computation
        #
        # First iteration: pixel_values = [1, 3, 224, 224]
        # Subsequent iterations: pixel_values = None
        #
        # The model knows to skip vision processing when pixel_values is None
        pixel_values = None

    # ====================================================================
    # DECODE AND DISPLAY RESULT
    # ====================================================================

    # Concatenate all generated tokens into a single tensor
    #
    # generated_tokens is a list of tensors:
    # [tensor([42]), tensor([1234]), tensor([5678]), ...]
    #
    # torch.cat concatenates them:
    # tensor([42, 1234, 5678, ...])
    #
    # dim=-1: Concatenate along last dimension
    #
    # EXAMPLE:
    # Before: [tensor([42]), tensor([1234]), tensor([5678])]
    # After: tensor([42, 1234, 5678])
    generated_tokens = torch.cat(generated_tokens, dim=-1)

    # Decode token IDs back to text
    #
    # processor.tokenizer.decode():
    # - Converts token IDs to string
    # - skip_special_tokens=True: Removes <bos>, <eos>, etc.
    #
    # EXAMPLE:
    # generated_tokens = tensor([42, 1234, 5678, 9012, 3456])
    # Token 42 → "a"
    # Token 1234 → "cat"
    # Token 5678 → "sitting"
    # Token 9012 → "on"
    # Token 3456 → "mat"
    #
    # decoded = "a cat sitting on mat"
    decoded = processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # Print the complete response
    #
    # Format: Original prompt + Generated response
    #
    # EXAMPLE:
    # prompt = "describe"
    # decoded = "a cat sitting on mat"
    # Output: "describe a cat sitting on mat"
    #
    # This shows both what we asked and what the model generated
    print(prompt + decoded)


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================


def main(
    model_path: str = None,
    prompt: str = None,
    image_file_path: str = None,
    max_tokens_to_generate: int = 100,
    temperature: float = 0.8,
    top_p: float = 0.9,
    do_sample: bool = False,
    only_cpu: bool = False,
):
    """
    Main entry point for inference script.
    
    This function:
    1. Detects available device (CUDA, MPS, or CPU)
    2. Loads the model and tokenizer
    3. Creates the processor
    4. Runs inference
    
    Args:
        model_path: Path or HuggingFace model ID
                   EXAMPLE: "google/paligemma-3b-pt-224"
                   Or local path: "./models/paligemma"
        
        prompt: Text prompt for the model
               EXAMPLE: "What is in this image?"
               EXAMPLE: "describe"
               EXAMPLE: "count the objects"
        
        image_file_path: Path to input image
                        EXAMPLE: "./images/cat.jpg"
                        Supports: JPEG, PNG, BMP, etc.
        
        max_tokens_to_generate: Maximum length of response
                               EXAMPLE: 100 (typical)
                               Range: 1 to 1000+
        
        temperature: Sampling temperature
                    EXAMPLE: 0.8 (balanced)
                    0.1 = very deterministic
                    1.0 = standard
                    2.0 = very creative
        
        top_p: Nucleus sampling threshold
              EXAMPLE: 0.9 (good default)
              0.95 = more diverse
              0.8 = more focused
        
        do_sample: Use sampling (True) or greedy (False)
                  True = creative, diverse
                  False = deterministic, safe
        
        only_cpu: Force CPU usage even if GPU available
                 True = use CPU only
                 False = use GPU if available
    
    USAGE EXAMPLES:
    
    1. Basic usage (greedy decoding):
       python inference.py \
           --model_path="google/paligemma-3b-pt-224" \
           --prompt="describe" \
           --image_file_path="cat.jpg"
    
    2. Creative generation (sampling):
       python inference.py \
           --model_path="google/paligemma-3b-pt-224" \
           --prompt="What is happening in this image?" \
           --image_file_path="scene.jpg" \
           --do_sample=True \
           --temperature=0.9 \
           --top_p=0.95
    
    3. Factual Q&A (greedy, low temp):
       python inference.py \
           --model_path="google/paligemma-3b-pt-224" \
           --prompt="How many cats are in the image?" \
           --image_file_path="cats.jpg" \
           --do_sample=True \
           --temperature=0.3
    
    4. CPU-only (for debugging):
       python inference.py \
           --model_path="google/paligemma-3b-pt-224" \
           --prompt="describe" \
           --image_file_path="test.jpg" \
           --only_cpu=True
    """

    # ====================================================================
    # DEVICE SELECTION
    # ====================================================================

    # Default to CPU
    device = "cpu"

    # Check for GPU availability (unless forced to CPU)
    if not only_cpu:
        # Check for NVIDIA CUDA
        #
        # torch.cuda.is_available():
        # - Returns True if CUDA is installed and GPU detected
        # - Requires: CUDA toolkit + compatible NVIDIA GPU
        # - Typical for: Linux/Windows with NVIDIA GPUs
        #
        # EXAMPLE:
        # GPU: NVIDIA RTX 3090 → device = "cuda"
        # No GPU → device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        # Check for Apple Silicon (M1/M2/M3)
        #
        # torch.backends.mps.is_available():
        # - Returns True on Apple Silicon Macs
        # - Uses Metal Performance Shaders
        # - Requires: macOS 12.3+ with M1/M2/M3 chip
        #
        # EXAMPLE:
        # MacBook Pro M1 → device = "mps"
        # Intel Mac → device = "cpu"
        elif torch.backends.mps.is_available():
            device = "mps"

    print("Device in use:", device)

    # ====================================================================
    # MODEL LOADING
    # ====================================================================

    # Load model and tokenizer from HuggingFace or local path
    #
    # load_hf_model() handles:
    # - Downloading model weights (if not cached)
    # - Loading model architecture
    # - Loading tokenizer
    # - Moving model to correct device
    #
    # EXAMPLE:
    # model_path = "google/paligemma-3b-pt-224"
    # Downloads ~6GB model from HuggingFace
    # Returns: (model, tokenizer)
    print(f"Loading model from {model_path}")
    model, tokenizer = load_hf_model(model_path, device)

    # Move model to device and set to evaluation mode
    #
    # .to(device):
    # - Moves all model parameters to target device
    # - CUDA: Moves to GPU memory
    # - MPS: Moves to Metal GPU
    # - CPU: Already on CPU
    #
    # .eval():
    # - Sets model to evaluation mode
    # - Disables dropout layers
    # - Disables batch normalization updates
    # - Essential for inference!
    #
    # WHY .eval()?
    # - Training mode: Layers behave differently (dropout, batchnorm)
    # - Eval mode: Deterministic behavior for inference
    # - Forgetting .eval() can cause inconsistent results!
    model = model.to(device).eval()

    # ====================================================================
    # PROCESSOR SETUP
    # ====================================================================

    # Get vision configuration from model
    #
    # num_image_tokens: Number of patch tokens (e.g., 256)
    # image_size: Input image size (e.g., 224)
    #
    # These are model-specific and come from the config
    num_image_tokens = model.config.vision_config.num_image_tokens
    image_size = model.config.vision_config.image_size

    # Create processor for image and text preprocessing
    #
    # PaliGemmaProcessor handles:
    # - Image preprocessing (resize, normalize, etc.)
    # - Text tokenization (with image tokens)
    # - Creating attention masks
    #
    # Configured with model-specific parameters
    processor = PaliGemmaProcessor(tokenizer, num_image_tokens, image_size)

    # ====================================================================
    # RUN INFERENCE
    # ====================================================================

    print("Running inference")

    # Disable gradient computation
    #
    # torch.no_grad():
    # - Context manager that disables gradient tracking
    # - Saves memory (no need to store gradients)
    # - Faster (no backward pass computation)
    # - Essential for inference!
    #
    # WHY?
    # During training: Need gradients for backpropagation
    # During inference: Don't need gradients, only forward pass
    #
    # MEMORY SAVINGS:
    # With gradients: ~2× memory usage
    # Without gradients: ~1× memory usage
    with torch.no_grad():
        test_inference(
            model,
            processor,
            device,
            prompt,
            image_file_path,
            max_tokens_to_generate,
            temperature,
            top_p,
            do_sample,
        )


# ====================================================================
# SCRIPT ENTRY POINT
# ====================================================================

if __name__ == "__main__":
    # Use fire to create command-line interface
    #
    # fire.Fire(main):
    # - Automatically converts main() arguments to CLI flags
    # - Handles type conversion (str, int, float, bool)
    # - Provides help text
    # - Makes script easy to use from command line
    #
    # EXAMPLE USAGE:
    # python inference.py \
    #     --model_path="google/paligemma-3b-pt-224" \
    #     --prompt="describe this image" \
    #     --image_file_path="cat.jpg" \
    #     --max_tokens_to_generate=50 \
    #     --temperature=0.8 \
    #     --top_p=0.9 \
    #     --do_sample=True
    #
    # Help text:
    # python inference.py --help
    fire.Fire(main)


# ============================================================================
# SUMMARY: COMPLETE INFERENCE PIPELINE
# ============================================================================
"""
WHAT WE BUILT:

1. Device Selection
   - Auto-detect CUDA, MPS, or CPU
   - Move all tensors to correct device

2. Input Processing
   - Load and preprocess image
   - Format and tokenize text prompt
   - Create attention masks

3. Autoregressive Generation
   - Generate one token at a time
   - Use KV-cache for efficiency
   - Stop at EOS token or max length

4. Sampling Strategies
   - Greedy: Deterministic, safe
   - Top-p: Creative, controlled randomness
   - Temperature: Control diversity

5. Output Decoding
   - Convert token IDs to text
   - Display final response

KEY CONCEPTS:

✓ Autoregressive generation (one token at a time)
✓ KV-cache optimization (avoid recomputation)
✓ Top-p (nucleus) sampling
✓ Temperature scaling
✓ Greedy vs sampling trade-off
✓ Device management (CPU/GPU)

USAGE TIPS:

Factual questions:
- Use greedy decoding or low temperature
- Example: "How many objects?"

Creative descriptions:
- Use sampling with moderate temperature
- Example: "Describe the scene creatively"

Balanced:
- do_sample=True, temperature=0.8, top_p=0.9
- Good for most tasks

Fast inference:
- KV-cache is automatic (already optimized!)
- Use GPU if available
- Greedy decoding is faster than sampling

"""
