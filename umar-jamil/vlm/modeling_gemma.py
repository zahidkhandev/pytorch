"""
================================================================================
PALIGEMMA: MULTIMODAL (VISION + LANGUAGE) MODEL - COMPLETE IMPLEMENTATION
================================================================================

This code implements PaliGemma, a model that can understand both images and text.
Think of it like teaching a computer to "see" an image (like a photo of a beach)
and "understand" a question about it (like "where is the photographer?"), then
generate an answer in plain English (like "in a hammock under a tree").

REAL-WORLD ANALOGY:
Imagine you're helping a friend who can't see. You describe what's in a photo,
they process that description along with a question, and give you an answer.
That's essentially what this model does, but it processes the image directly.

The model has three main parts:
1. VISION ENCODER (SigLIP): Converts images into numbers (embeddings)
2. LANGUAGE MODEL (Gemma): Processes text and generates responses
3. PROJECTOR: Bridges the vision and language parts together

Author: Based on PaliGemma paper (https://arxiv.org/pdf/2407.07726)
Video Tutorial: https://www.youtube.com/watch?v=vAmKB7iPkWw
================================================================================
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import CrossEntropyLoss

# Import the vision model (SigLIP) that processes images
from modeling_siglip import SiglipVisionConfig, SiglipVisionModel

# ============================================================================
# KV-CACHE: MEMORY OPTIMIZATION FOR FAST TEXT GENERATION
# ============================================================================
"""
WHAT IS KV-CACHE AND WHY DO WE NEED IT?

Imagine you're writing a story, one word at a time. Each time you write a new word,
you need to re-read the ENTIRE story from the beginning to understand the context.
This would be extremely slow and wasteful!

KV-Cache solves this problem by "remembering" the context from previous words,
so you only need to process the NEW word, not everything you've already written.

SIMPLE EXAMPLE:
Let's say the model is generating: "The cat sat on the"...

Without KV-Cache (SLOW):
- Generate word 1: "The" → Process "The"
- Generate word 2: "cat" → Process "The" + "cat" (reprocessing "The")
- Generate word 3: "sat" → Process "The" + "cat" + "sat" (reprocessing everything!)
- Generate word 4: "on" → Process "The" + "cat" + "sat" + "on" (even worse!)

With KV-Cache (FAST):
- Generate word 1: "The" → Process "The", SAVE its context
- Generate word 2: "cat" → Only process "cat", use SAVED context from "The"
- Generate word 3: "sat" → Only process "sat", use SAVED context from "The cat"
- Generate word 4: "on" → Only process "on", use SAVED context from "The cat sat"

This makes generation 10-100x faster!

TECHNICAL DETAILS:
In the attention mechanism, we compute three things for each token:
- Query (Q): "What am I looking for?"
- Key (K): "What information do I have?"
- Value (V): "What is my actual content?"

The Keys and Values from previous tokens don't change, so we can cache them!
"""


class KVCache:
    """
    This class stores the Key and Value tensors from previous tokens during generation.

    Think of it as a notebook where you write down important information from each
    word you've processed, so you don't have to re-read everything later.
    """

    def __init__(self) -> None:
        """
        Initialize empty storage for keys and values.

        We use lists because we have multiple layers in the model, and each layer
        needs its own separate cache.

        ANALOGY: Like having different notebooks for different subjects in school.
        Each layer = one subject = one notebook.
        """
        # List of tensors, one for each layer of the model
        # Each tensor stores all the "keys" computed so far for that layer
        self.key_cache: List[torch.Tensor] = []

        # List of tensors, one for each layer of the model
        # Each tensor stores all the "values" computed so far for that layer
        self.value_cache: List[torch.Tensor] = []

    def num_items(self) -> int:
        """
        Returns how many tokens we've cached so far.

        ANALOGY: "How many pages have I written in my notebook?"

        WHY WE NEED THIS:
        When generating the next token, we need to know the position of the new token.
        If we've cached 5 tokens already, the new token is at position 6.

        Returns:
            int: Number of tokens stored in the cache (same as sequence length so far)
        """
        # If cache is empty, we haven't processed any tokens yet
        if len(self.key_cache) == 0:
            return 0
        else:
            # The shape of key_cache is [Batch_Size, Num_Heads_KV, Seq_Len, Head_Dim]
            # We return the sequence length dimension (index -2)
            #
            # EXAMPLE: If shape is [1, 8, 5, 64], this means:
            # - Batch size: 1 (processing 1 sequence)
            # - Number of attention heads: 8
            # - Sequence length: 5 (we've cached 5 tokens)
            # - Head dimension: 64 (size of each attention head)
            #
            # So we return 5 (the sequence length)
            return self.key_cache[0].shape[-2]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Add new keys and values to the cache for a specific layer.

        SIMPLE ANALOGY:
        You're writing in your notebook (cache). Each time you learn something new
        (process a new token), you write it down (concatenate to cache).

        Args:
            key_states: The NEW key tensor for the current token(s)
                       Shape: [Batch_Size, Num_Heads_KV, New_Seq_Len, Head_Dim]
                       Usually New_Seq_Len = 1 (one token at a time during generation)

            value_states: The NEW value tensor for the current token(s)
                         Shape: [Batch_Size, Num_Heads_KV, New_Seq_Len, Head_Dim]

            layer_idx: Which layer of the model is calling this function
                      (Layer 0, Layer 1, Layer 2, etc.)

        Returns:
            Tuple of (all_keys, all_values):
                - all_keys: Old keys + new keys concatenated
                - all_values: Old values + new values concatenated

        DETAILED EXAMPLE:
        Imagine we're generating text token by token:

        Step 1: Process "The"
            - layer_idx = 0
            - key_cache[0] doesn't exist yet
            - We create it: key_cache[0] = keys_for_"The"
            - Return: keys_for_"The"

        Step 2: Process "cat"
            - layer_idx = 0
            - key_cache[0] exists (has keys for "The")
            - We concatenate: key_cache[0] = [keys_for_"The", keys_for_"cat"]
            - Return: keys for both "The" and "cat"

        Step 3: Process "sat"
            - layer_idx = 0
            - key_cache[0] has keys for "The cat"
            - We concatenate: key_cache[0] = [keys_for_"The", keys_for_"cat", keys_for_"sat"]
            - Return: keys for "The cat sat"
        """

        # Check if this is the first time we're caching for this layer
        if len(self.key_cache) <= layer_idx:
            # This layer doesn't have a cache yet, so create one
            #
            # WHY THIS HAPPENS:
            # On the very first token, no layers have cached anything yet.
            # Layer 0 calls update() first, creates its cache.
            # Then Layer 1 calls update(), creates its cache, etc.
            #
            # ANALOGY: First day of school, you get a new notebook for each subject.

            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            # This layer already has cached keys/values, so we ADD the new ones
            #
            # We use torch.cat (concatenate) to join old and new tensors
            # dim=-2 means we concatenate along the sequence length dimension
            #
            # SHAPE EXAMPLE:
            # Old cache: [Batch=1, Heads=8, SeqLen=5, Dim=64]  (5 tokens cached)
            # New keys:  [Batch=1, Heads=8, SeqLen=1, Dim=64]  (1 new token)
            # Result:    [Batch=1, Heads=8, SeqLen=6, Dim=64]  (6 tokens total)
            #
            # The sequence length grows: 5 + 1 = 6

            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=-2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=-2
            )

        # Return ALL the keys and values (old + new) for this layer
        # The attention mechanism needs all of them to compute context
        #
        # WHY: When processing the word "sat" in "The cat sat", the model needs
        # to look at keys/values from "The" and "cat" to understand context.
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


# ============================================================================
# CONFIGURATION CLASSES: THE "BLUEPRINTS" FOR OUR MODEL
# ============================================================================
"""
Configuration classes define the "shape" and "size" of our model.

ANALOGY: Think of these as blueprints for building a house.
- How many rooms? (num_hidden_layers)
- How big is each room? (hidden_size)
- How many windows? (num_attention_heads)

Different blueprints = different sized models:
- Small model: Faster, less accurate (like a small house)
- Large model: Slower, more accurate (like a mansion)
"""


class GemmaConfig:
    """
    Configuration for the Gemma language model (the "text brain" of PaliGemma).

    This defines the architecture of the Transformer that processes text and generates
    responses. Every parameter here affects the model's size, speed, and capabilities.

    REAL-WORLD ANALOGY:
    Think of this as configuring a translator's brain:
    - vocab_size: How many words does the translator know?
    - hidden_size: How complex are the translator's thoughts?
    - num_hidden_layers: How many times does the translator "think" about the input?
    - num_attention_heads: How many different perspectives can the translator consider?
    """

    def __init__(
        self,
        vocab_size: int,  # Total number of possible tokens (words/subwords)
        hidden_size: int,  # Size of the main embedding vector
        intermediate_size: int,  # Size of the feed-forward network middle layer
        num_hidden_layers: int,  # Number of transformer layers (depth of model)
        num_attention_heads: int,  # Number of attention heads in multi-head attention
        num_key_value_heads: int,  # Number of heads for keys/values (for efficiency)
        head_dim: int = 256,  # Dimension of each attention head
        max_position_embeddings: int = 8192,  # Maximum sequence length the model can handle
        rms_norm_eps: float = 1e-6,  # Small value for numerical stability in normalization
        rope_theta: float = 10000.0,  # Base frequency for rotary position embeddings
        attention_bias: bool = False,  # Whether to use bias in attention projections
        attention_dropout: float = 0.0,  # Dropout rate in attention (we don't use it)
        pad_token_id: Optional[int] = None,  # Special token ID for padding sequences
        num_image_tokens: Optional[int] = None,  # Number of tokens used for image
        **kwargs,
    ):
        """
        Initialize the Gemma language model configuration.

        PARAMETER EXPLANATIONS WITH EXAMPLES:

        vocab_size = 257152
            How many different tokens (words/pieces) the model knows.
            EXAMPLE: English has ~170,000 words, but we use subwords for efficiency.
            The word "unhappiness" might be split into: "un" + "happiness"

        hidden_size = 2048
            The size of the vector representing each token internally.
            ANALOGY: If each token is a person, this is how many characteristics
            we track for each person (height, weight, age, hair color, etc.)
            Bigger = more detailed representation = better understanding

        intermediate_size = 8192 (usually 4× hidden_size)
            Size of the middle layer in the feed-forward network.
            WHY BIGGER? The model expands the representation, processes it in a
            bigger space, then compresses it back. This helps learn complex patterns.
            ANALOGY: Like spreading out puzzle pieces to see them better, then
            putting them back together.

        num_hidden_layers = 18
            How many transformer layers we stack.
            ANALOGY: Like reading a paragraph 18 times, each time understanding
            it deeper. First pass: basic meaning. Second pass: nuances. Etc.
            More layers = deeper understanding but slower processing

        num_attention_heads = 8
            How many "perspectives" the model considers simultaneously.
            EXAMPLE: When reading "The bank is near the river":
            - Head 1 might focus on financial meaning of "bank"
            - Head 2 might focus on geographical meaning
            - Head 3 might focus on the relationship "bank-river"
            Multiple heads = multiple ways of understanding the same text

        num_key_value_heads = 4 (can be less than num_attention_heads)
            For efficiency, we use fewer key/value heads than query heads.
            This is called "Grouped Query Attention" (GQA).
            WHY? Saves memory and computation while maintaining performance.
            EXAMPLE: 8 query heads share 4 key/value heads (ratio 2:1)

        head_dim = 256
            Size of each attention head.
            MATH: hidden_size = num_attention_heads × head_dim
            EXAMPLE: 2048 = 8 × 256
            WHY SPLIT? Instead of one huge attention, we have multiple smaller
            ones, each specializing in different aspects.

        max_position_embeddings = 8192
            Maximum number of tokens the model can process at once.
            EXAMPLE: At ~4 characters per token, this is ~32,000 characters,
            or about 20-30 pages of text.
            Longer sequences = more context but slower and more memory

        rms_norm_eps = 0.000001 (1e-6)
            Tiny number added during normalization to prevent division by zero.
            TECHNICAL: If all activations are zero, we'd divide by zero. Adding
            1e-6 prevents this without affecting normal calculations.

        rope_theta = 10000.0
            Base frequency for Rotary Position Embeddings (RoPE).
            WHAT IT DOES: Encodes position information (1st word, 2nd word, etc.)
            WHY 10000? It's been found to work well empirically. Lower values
            = higher frequency rotations = better for shorter sequences.

        attention_bias = False
            Whether to add learnable bias terms in attention computations.
            WHY FALSE? Modern models found they work fine without it, saving parameters.

        attention_dropout = 0.0
            Randomly "drop" some attention connections during training.
            WHY 0.0? We're not training, just loading pre-trained weights.
            If training, typical values: 0.1 (drop 10% of connections)

        pad_token_id = None
            Special token used to pad shorter sequences to the same length.
            EXAMPLE: To process batches, all sequences must be same length:
            Sequence 1: "Hello how are you" [pad] [pad]
            Sequence 2: "I am fine thank you today"
            Both are now 6 tokens long.

        num_image_tokens = 256 (calculated later)
            How many tokens represent one image.
            CALCULATION: (image_size / patch_size)²
            EXAMPLE: 224×224 image, 14×14 patches: (224/14)² = 16² = 256 tokens
        """

        # Save all the parameters as instance variables
        # These will be used throughout the model to determine its structure

        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.pad_token_id = pad_token_id
        self.num_image_tokens = num_image_tokens


class PaliGemmaConfig:
    """
    Top-level configuration that combines vision and language models.

    This is the "master blueprint" that defines the complete PaliGemma model
    by bringing together SigLIP (vision) and Gemma (language).

    ANALOGY: Like a blueprint for a smart home that combines:
    - A camera system (vision encoder)
    - A computer system (language model)
    - A connector between them (projector)
    """

    def __init__(
        self,
        vision_config: Optional[Dict[str, Any]] = None,
        text_config: Optional[Dict[str, Any]] = None,
        ignore_index: int = -100,
        image_token_index: int = 256000,
        vocab_size: int = 257152,
        projection_dim: int = 2048,
        hidden_size: int = 2048,
        pad_token_id: Optional[int] = None,
        **kwargs,
    ):
        """
        Initialize the complete PaliGemma configuration.

        PARAMETER EXPLANATIONS:

        ignore_index = -100
            Used during training to ignore certain positions when calculating loss.
            EXAMPLE: When calculating how wrong the model is, we ignore padding tokens.
            WHY -100? It's a convention in PyTorch's loss functions.

        image_token_index = 256000
            Special token ID that marks "insert image here" in the text.
            EXAMPLE: The input might look like:
            [IMAGE_TOKEN_256000] "What is in this photo?"
            The model knows to insert the image embeddings where it sees 256000.

        vocab_size = 257152
            Total vocabulary including:
            - Regular text tokens (~257,000)
            - Special tokens (image marker, padding, etc.)
            - Location tokens for detection (1024 tokens: <loc0000> to <loc1023>)
            - Segmentation tokens (128 tokens: <seg000> to <seg127>)

        projection_dim = 2048
            Dimension for projecting vision to language space (must match!)

        hidden_size = 2048
            Standard embedding dimension used throughout the model.
        """

        self.ignore_index = ignore_index
        self.image_token_index = image_token_index
        self.vocab_size = vocab_size
        self.projection_dim = projection_dim
        self.hidden_size = hidden_size
        self.is_encoder_decoder = False  # PaliGemma is decoder-only (like GPT)
        self.pad_token_id = pad_token_id

        # Create vision configuration from dictionary or use empty dict
        if vision_config is None:
            vision_config = {}
        self.vision_config = SiglipVisionConfig(**vision_config)

        # Create text configuration from dictionary or use empty dict
        if text_config is None:
            text_config = {}
        self.text_config = GemmaConfig(**text_config, pad_token_id=pad_token_id)

        # Calculate how many tokens represent one image
        # Formula: (image_size / patch_size)²
        # EXAMPLE: 224×224 image, 14×14 patches: (224/14)² = 16² = 256 image tokens
        self.text_config.num_image_tokens = (
            self.vision_config.image_size // self.vision_config.patch_size
        ) ** 2

        # Set projection dimension for vision encoder
        self.vision_config.projection_dim = projection_dim

        # Use vocabulary size from text config as the final vocab size
        self.vocab_size = self.text_config.vocab_size


# ============================================================================
# NORMALIZATION LAYER: STABILIZING ACTIVATIONS
# ============================================================================
"""
WHY DO WE NEED NORMALIZATION?

Imagine you're baking a cake with friends, and everyone uses different measuring cups:
- Person A's "1 cup" is actually 200ml
- Person B's "1 cup" is actually 350ml
- Person C's "1 cup" is actually 180ml

The cake would turn out terrible! Normalization is like making sure everyone uses
the SAME measuring standard.

In neural networks, without normalization:
- Some values might be 0.001 (tiny)
- Others might be 1000.0 (huge)
- This makes training unstable (like that cake!)

Normalization rescales everything to a consistent range, making training stable.
"""


class GemmaRMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    This is a simpler, faster version of LayerNorm that normalizes values based
    on their magnitude (RMS = Root Mean Square).

    WHAT IT DOES:
    Takes a vector of numbers and rescales them so they have a consistent magnitude.

    SIMPLE EXAMPLE:
    Input:  [1, 2, 3, 4, 5]
    Step 1: Square each number: [1, 4, 9, 16, 25]
    Step 2: Take mean: (1+4+9+16+25) / 5 = 11
    Step 3: Take square root: √11 ≈ 3.317
    Step 4: Divide input by this: [1/3.317, 2/3.317, 3/3.317, 4/3.317, 5/3.317]
           = [0.30, 0.60, 0.90, 1.21, 1.51]
    Step 5: Multiply by learned weight and return

    WHY RMS INSTEAD OF LAYERNORM?
    - LayerNorm: Subtracts mean, then divides by standard deviation
    - RMSNorm: Just divides by RMS (no mean subtraction)
    - RMSNorm is 10-15% faster and works just as well for language models!
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        """
        Args:
            dim: Dimension of the input vectors (e.g., 2048)
            eps: Small value for numerical stability (prevents division by zero)
                EXAMPLE: If all values are 0, we'd divide by 0. Adding 1e-6 prevents this.
        """
        super().__init__()

        # Epsilon (ε) is a tiny number added for numerical stability
        # If RMS becomes zero, dividing by zero would crash. Adding eps prevents this.
        self.eps = eps

        # Learnable weight parameter, one value per dimension
        # This allows the model to scale the normalized output
        # Initialized to zeros, which means initial multiplier is (1 + 0) = 1
        #
        # WHY START AT ZERO?
        # Starting at zero means the layer initially acts like an identity function:
        # output = input * (1 + 0) = input
        # During training, the model learns how much to scale each dimension.
        #
        # Shape: [dim]
        # EXAMPLE: For dim=2048, this is a vector of 2048 learnable numbers
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        """
        Compute the RMS normalization (the core math).

        Args:
            x: Input tensor of any shape [..., dim]
               EXAMPLE: [Batch=2, Seq=10, Dim=2048]

        Returns:
            Normalized tensor of the same shape

        STEP-BY-STEP MATH EXPLANATION:
        Let's use a simple 1D example: x = [3, 4]

        Step 1: Square each element
            x.pow(2) = [9, 16]

        Step 2: Take mean across last dimension (dim=-1)
            mean = (9 + 16) / 2 = 12.5
            (keepdim=True keeps it as [12.5] instead of scalar 12.5)

        Step 3: Add epsilon for safety
            12.5 + 0.000001 = 12.500001

        Step 4: Take reciprocal square root (1/√x)
            rsqrt(12.500001) = 1/√12.500001 = 1/3.536 = 0.283
            (rsqrt is faster than 1/sqrt in hardware)

        Step 5: Multiply input by this value
            [3, 4] * 0.283 = [0.849, 1.132]

        RESULT: The vector now has a normalized magnitude!
        """
        # x.pow(2): Square each element
        # .mean(-1, keepdim=True): Average over last dimension, keep the dimension
        # + self.eps: Add tiny value for numerical stability
        # torch.rsqrt: Reciprocal square root (1/√x) - this is faster than 1/sqrt
        # x * ...: Multiply input by the scaling factor
        #
        # FINAL FORMULA: x / √(mean(x²) + ε)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization to the input.

        Args:
            x: Input tensor, shape [..., dim]
               EXAMPLE: [Batch=2, Seq=512, Hidden=2048]

        Returns:
            Normalized tensor, same shape as input

        WHY THE COMPLICATED FLOW?
        1. Convert to float32: Higher precision for math operations
        2. Normalize: Apply the RMS formula
        3. Scale: Multiply by (1 + learned_weight)
        4. Convert back: Return to original data type

        WHY (1 + weight)?
        - If weight = 0 (initial state), multiplier is 1 (no change)
        - If weight = 0.5, multiplier is 1.5 (scale up)
        - If weight = -0.5, multiplier is 0.5 (scale down)
        - The model learns the optimal scaling during training
        """
        # Convert to float32 for numerical precision
        # WHY? float16/bfloat16 can have precision issues in math operations
        # float32 is more accurate but uses more memory
        output = self._norm(x.float())

        # Apply learned scaling: multiply by (1 + weight)
        # self.weight.float() converts weight parameter to float32
        # The "+ 1.0" means weights start at 0 but act as multipliers starting from 1
        #
        # EXAMPLE with weight = [0.1, -0.05, 0.2, ...]:
        # Multiplier becomes [1.1, 0.95, 1.2, ...]
        output = output * (1.0 + self.weight.float())

        # Convert back to original data type (e.g., bfloat16 for efficiency)
        # type_as(x) matches the output type to input type
        return output.type_as(x)


# ============================================================================
# ROTARY POSITION EMBEDDINGS: TELLING THE MODEL WHERE WORDS ARE
# ============================================================================
"""
WHY DO WE NEED POSITION INFORMATION?

Consider these two sentences:
1. "The dog chased the cat"
2. "The cat chased the dog"

Same words, completely different meanings! The ORDER matters.

But attention mechanism has a problem: it's permutation-invariant.
Meaning: ["dog", "chased", "cat"] looks the same as ["cat", "chased", "dog"]

We need to tell the model: "This is word #1, this is word #2, etc."

ROTARY POSITION EMBEDDINGS (RoPE) - THE CLEVER SOLUTION:

Instead of adding position numbers, we ROTATE the vectors in a high-dimensional space.
Think of it like a clock: the hand's angle tells you the time.

SIMPLE ANALOGY:
Imagine each word is a stick, and we rotate it by an angle based on its position:
- Word at position 0: rotated 0°
- Word at position 1: rotated 10°
- Word at position 2: rotated 20°
- Word at position 3: rotated 30°

When two words "interact" (in attention), the angle BETWEEN their rotations
tells us their RELATIVE distance:
- Position 1 and 2: 10° difference (adjacent words)
- Position 1 and 5: 40° difference (4 words apart)

This is beautiful because:
1. The model learns relative distances, not absolute positions
2. It can handle sequences longer than it was trained on
3. It's completely deterministic (no extra parameters to learn)
"""


class GemmaRotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings (RoPE) - Encodes position by rotating vectors.

    TECHNICAL OVERVIEW:
    - We work in pairs of dimensions (dimension 0&1, 2&3, 4&5, etc.)
    - Each pair gets rotated by an angle that depends on:
      a) The position in the sequence (1st word, 2nd word, etc.)
      b) Which dimension pair we're looking at (different frequencies)

    WHY DIFFERENT FREQUENCIES FOR DIFFERENT DIMENSIONS?
    - Low dimensions: Rotate fast (high frequency) - good for nearby words
    - High dimensions: Rotate slow (low frequency) - good for distant words
    - This gives the model both short-range and long-range position awareness!
    """

    def __init__(
        self,
        dim: int,  # Head dimension (e.g., 256)
        max_position_embeddings: int = 2048,  # Max sequence length
        base: float = 10000.0,  # Base for frequency calculation
        device=None,
    ):
        """
        Initialize the rotary position embedding.

        Args:
            dim: Dimension of each attention head (must be even!)
                EXAMPLE: If head_dim=256, we have 128 pairs of dimensions

            max_position_embeddings: Maximum sequence length
                EXAMPLE: 2048 means we can handle sequences up to 2048 tokens

            base: Base for calculating rotation frequencies
                WHY 10000? Empirically found to work well. It creates a good range
                of frequencies from fast (for nearby positions) to slow (for distant positions).

            device: Which device (CPU/GPU) to create tensors on

        WHAT WE COMPUTE:
        For each dimension pair i (where i = 0, 1, 2, ..., dim/2 - 1):
            θ_i = base^(-2i/dim) = 1 / (base^(2i/dim))

        EXAMPLE with dim=4, base=10000:
            i=0: θ_0 = 10000^(-0/4) = 10000^0 = 1.0
            i=1: θ_1 = 10000^(-2/4) = 10000^(-0.5) = 1/100 = 0.01

        These θ values are the "base frequencies" for each dimension pair.
        """
        super().__init__()

        self.dim = dim  # Dimension of the attention head
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Calculate the theta (θ) values for each dimension pair
        # These are the base frequencies that will be multiplied by position
        #
        # MATH FORMULA: θ_i = base^(-2i/dim) where i goes from 0 to dim/2
        #
        # STEP BY STEP:
        # 1. torch.arange(0, self.dim, 2, dtype=torch.int64)
        #    Creates: [0, 2, 4, 6, ..., dim-2]
        #    WHY step=2? Because we work with dimension PAIRS
        #    EXAMPLE for dim=8: [0, 2, 4, 6]
        #
        # 2. .float() / self.dim
        #    Converts to float and divides by dim
        #    EXAMPLE: [0, 2, 4, 6] / 8 = [0.0, 0.25, 0.5, 0.75]
        #
        # 3. self.base ** (...)
        #    Raises base to these powers
        #    EXAMPLE: 10000^[0.0, 0.25, 0.5, 0.75] = [1.0, 10.0, 100.0, 1000.0]
        #
        # 4. 1.0 / (...)
        #    Takes reciprocal
        #    EXAMPLE: [1.0, 0.1, 0.01, 0.001]
        #
        # INTERPRETATION:
        # - First pair (dim 0,1): Fast rotation (freq=1.0)
        # - Second pair (dim 2,3): Slower rotation (freq=0.1)
        # - Third pair (dim 4,5): Even slower (freq=0.01)
        # - Last pair: Slowest rotation (freq=0.001)
        inv_freq = 1.0 / (
            self.base
            ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim)
        )

        # Register as a buffer (not a trainable parameter, but saved with model)
        # persistent=False means it won't be saved in checkpoints (can be recomputed)
        self.register_buffer("inv_freq", tensor=inv_freq, persistent=False)

    @torch.no_grad()  # Don't compute gradients (this is used during inference)
    def forward(
        self,
        x: torch.Tensor,  # Input tensor (just used for device/dtype)
        position_ids: torch.LongTensor,  # Position of each token [Batch, Seq_Len]
        seq_len: Optional[int] = None,  # Sequence length (unused, for compatibility)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute cos and sin values for rotary embeddings.

        Args:
            x: Input tensor (used to get device and dtype)
               Shape: [Batch, Num_Heads, Seq_Len, Head_Dim]

            position_ids: Position index for each token
               Shape: [Batch, Seq_Len]
               EXAMPLE: [[0, 1, 2, 3, 4]] for a sequence of 5 tokens

            seq_len: Optional sequence length (not used here)

        Returns:
            Tuple of (cos, sin) tensors, both with shape [Batch, Seq_Len, Head_Dim]
            These will be used to rotate the query and key vectors.

        MATH EXPLANATION:
        For each position p and dimension pair i:
            angle = p * θ_i

        We return cos(angle) and sin(angle) for all positions and dimensions.

        EXAMPLE:
        Position 0: angles = [0*1.0, 0*0.1, 0*0.01, ...] = [0, 0, 0, ...]
        Position 1: angles = [1*1.0, 1*0.1, 1*0.01, ...] = [1.0, 0.1, 0.01, ...]
        Position 2: angles = [2*1.0, 2*0.1, 2*0.01, ...] = [2.0, 0.2, 0.02, ...]

        Low dimensions rotate fast (large angles), high dimensions rotate slow!
        """

        # Move inv_freq to the same device as input tensor
        self.inv_freq.to(x.device)

        # Expand inv_freq to match batch size
        # inv_freq shape: [Head_Dim // 2]
        # We need: [Batch_Size, Head_Dim // 2, 1]
        #
        # self.inv_freq[None, :, None] adds two dimensions:
        #   None at start: adds batch dimension
        #   None at end: adds dimension for matrix multiplication
        #
        # .expand(position_ids.shape[0], -1, 1):
        #   position_ids.shape[0] is batch size
        #   -1 means keep the dimension as is
        #   1 is the last dimension
        #
        # EXAMPLE: inv_freq [128] → [1, 128, 1] → [batch_size, 128, 1]
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)  # type: ignore
        )

        # Expand position_ids to prepare for matrix multiplication
        # position_ids shape: [Batch_Size, Seq_Len]
        # We need: [Batch_Size, 1, Seq_Len]
        #
        # [:, None, :] inserts a dimension in the middle
        #
        # EXAMPLE: position_ids [2, 10] → [2, 1, 10]
        position_ids_expanded = position_ids[:, None, :].float()

        # Use autocasting for mixed precision (performance optimization)
        device_type = x.device.type
        # MPS (Apple Silicon) doesn't support autocast well, fallback to CPU
        device_type = (
            device_type
            if isinstance(device_type, str) and device_type != "mps"
            else "cpu"
        )

        with torch.autocast(device_type=device_type, enabled=False):
            # Matrix multiply to get angles for each position and dimension
            #
            # inv_freq_expanded:     [Batch, Head_Dim//2, 1]
            # position_ids_expanded: [Batch, 1, Seq_Len]
            # Result (freqs):        [Batch, Head_Dim//2, Seq_Len]
            #
            # Then transpose(1, 2) to get: [Batch, Seq_Len, Head_Dim//2]
            #
            # WHAT THIS COMPUTES:
            # For each batch, position, and dimension pair:
            #   freqs[b, p, i] = position_ids[b, p] * inv_freq[i]
            #
            # EXAMPLE for position p=5, dimension i=2, inv_freq[2]=0.01:
            #   freqs[b, 5, 2] = 5 * 0.01 = 0.05 (this is the rotation angle)
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(
                1, 2
            )

            # Duplicate the frequencies to match full head dimension
            # We computed freqs for Head_Dim//2 (dimension pairs)
            # Now we duplicate to Head_Dim (full dimensions)
            #
            # torch.cat((freqs, freqs), dim=-1) concatenates along last dimension
            #
            # WHY? Because we'll apply the same rotation to both elements of each pair.
            # If dim 0,1 are a pair with angle θ, both get angle θ.
            #
            # SHAPE: [Batch, Seq_Len, Head_Dim//2] → [Batch, Seq_Len, Head_Dim]
            #
            # EXAMPLE: [angle0, angle1] → [angle0, angle1, angle0, angle1]
            emb = torch.cat((freqs, freqs), dim=-1)

            # Compute cosine and sine of all angles
            # These are the rotation matrices in trigonometric form
            #
            # For a 2D rotation by angle θ:
            # [x']   [cos(θ)  -sin(θ)] [x]
            # [y'] = [sin(θ)   cos(θ)] [y]
            #
            # We return cos and sin separately, and the rotation is applied
            # in the apply_rotary_pos_emb function
            cos = emb.cos()
            sin = emb.sin()

        # Convert to same dtype as input and return
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate the second half of dimensions to the negative of the first half.
    This is used for applying the rotary position embedding.

    WHAT IT DOES:
    Given vector [a, b, c, d], returns [-c, -d, a, b]
    More generally: [x1, x2, ..., xn] → [-x(n/2+1), ..., -xn, x1, ..., x(n/2)]

    WHY?
    This implements the rotation formula. In 2D rotation:
    x' = x*cos(θ) - y*sin(θ)
    y' = x*sin(θ) + y*cos(θ)

    The "rotate_half" rearranges dimensions so we can apply this formula
    using element-wise operations instead of matrix multiplication.

    SIMPLE EXAMPLE:
    Input:  [1, 2, 3, 4, 5, 6, 7, 8]
    x1 (first half):  [1, 2, 3, 4]
    x2 (second half): [5, 6, 7, 8]
    Output: [-5, -6, -7, -8, 1, 2, 3, 4]

    Args:
        x: Input tensor of shape [..., dim] where dim is even
           EXAMPLE: [Batch=2, Heads=8, Seq=10, Dim=256]

    Returns:
        Rearranged tensor of the same shape
    """
    # Split the last dimension in half
    # x.shape[-1] // 2 is half the dimension size
    #
    # x[..., : x.shape[-1] // 2] means:
    #   ... = keep all preceding dimensions as is
    #   : x.shape[-1] // 2 = take first half of last dimension
    #
    # EXAMPLE with shape [..., 8]:
    #   x1 = x[..., :4]  (takes dimensions 0,1,2,3)
    #   x2 = x[..., 4:]  (takes dimensions 4,5,6,7)
    x1 = x[..., : x.shape[-1] // 2]  # First half
    x2 = x[..., x.shape[-1] // 2 :]  # Second half

    # Concatenate: negative of second half + first half
    # This rearrangement is key to the rotation formula
    #
    # RESULT: [-x2, x1] along the last dimension
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,  # Query tensor
    k: torch.Tensor,  # Key tensor
    cos: torch.Tensor,  # Cosine of rotation angles
    sin: torch.Tensor,  # Sine of rotation angles
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors.

    This implements the rotation formula:
        q_rotated = q * cos(θ) + rotate_half(q) * sin(θ)
        k_rotated = k * cos(θ) + rotate_half(k) * sin(θ)

    INTUITION:
    Imagine spinning a vector in 2D space:
    - The cos term keeps part of the original direction
    - The sin term adds the perpendicular direction
    - Together they create a rotation

    EXAMPLE IN 2D:
    Original vector: [x, y]
    Rotated by angle θ:
    new_x = x*cos(θ) - y*sin(θ)
    new_y = x*sin(θ) + y*cos(θ)

    We do this for all dimension pairs simultaneously!

    Args:
        q: Query tensor [Batch, Num_Heads, Seq_Len, Head_Dim]
        k: Key tensor [Batch, Num_Heads, Seq_Len, Head_Dim]
        cos: Cosine values [Batch, Seq_Len, Head_Dim]
        sin: Sine values [Batch, Seq_Len, Head_Dim]
        unsqueeze_dim: Which dimension to expand for broadcasting (adds head dimension)

    Returns:
        Tuple of (rotated_q, rotated_k), both same shape as inputs

    WHY ROTATE Q AND K?
    The dot product q·k after rotation encodes RELATIVE position information.
    If q is at position i and k is at position j, the rotation encodes (i-j).
    """
    # Add the head dimension to cos and sin for broadcasting
    # cos and sin are [Batch, Seq_Len, Head_Dim]
    # q and k are [Batch, Num_Heads, Seq_Len, Head_Dim]
    #
    # unsqueeze(unsqueeze_dim) adds a dimension at index 1
    # Result: [Batch, 1, Seq_Len, Head_Dim]
    #
    # WHY? So cos and sin can be broadcast across all attention heads
    # (the "1" dimension expands to match Num_Heads)
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Apply the rotation formula to queries
    # q_embed = q * cos(θ) + rotate_half(q) * sin(θ)
    #
    # STEP BY STEP:
    # 1. q * cos: Element-wise multiply query by cosine
    # 2. rotate_half(q): Rearrange dimensions ([-x2, x1])
    # 3. rotate_half(q) * sin: Multiply rearranged by sine
    # 4. Sum them: This is the rotated query!
    #
    # DIMENSION-WISE EXAMPLE (showing first 4 dimensions):
    # q = [q0, q1, q2, q3, ...]
    # rotate_half(q) = [-q2, -q3, q0, q1, ...]
    # q_rotated[0] = q0*cos - q2*sin
    # q_rotated[1] = q1*cos - q3*sin
    # q_rotated[2] = q2*cos + q0*sin
    # q_rotated[3] = q3*cos + q1*sin
    q_embed = (q * cos) + (rotate_half(q) * sin)

    # Apply the same rotation formula to keys
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


# ============================================================================
# FEED-FORWARD NETWORK (MLP): THE "THINKING" LAYER
# ============================================================================
"""
WHAT IS THE MLP (MULTI-LAYER PERCEPTRON)?

After attention (where tokens "talk to each other"), each token needs to
"think" about what it learned. The MLP does this thinking independently
for each token.

REAL-WORLD ANALOGY:
Imagine a classroom discussion:
1. ATTENTION: Students talk to each other and share ideas
2. MLP: Each student individually processes what they learned

The MLP doesn't look at other tokens - it just transforms each token's
representation into a richer, more useful form.

WHY THE GATING MECHANISM?

Traditional MLP: input → expand → activate → compress → output
Gated MLP: input → expand (2 paths) → gate × value → compress → output

ANALOGY: It's like having two streams of thought:
- Path 1 (gate): "How important is this information?" (acts as filter)
- Path 2 (value): "What is the information?" (actual content)
- Multiply them: Only important information passes through strongly

This gives the model more flexibility in what to emphasize or suppress.
"""


class GemmaMLP(nn.Module):
    """
    Feed-Forward Network with Gating (used in each transformer layer).

    This implements the formula:
        output = down_proj(GELU(gate_proj(x)) * up_proj(x))

    ARCHITECTURE:
        Input (hidden_size)
            ↓
        ┌───────────────────────────┐
        │                           │
        │  gate_proj                │  up_proj
        │  (hidden → intermediate)  │  (hidden → intermediate)
        │         ↓                 │         ↓
        │      GELU()              │    (no activation)
        │         ↓                 │         ↓
        └─────────┴─────────────────┘
                  ↓ (multiply)
            intermediate_size
                  ↓
             down_proj
        (intermediate → hidden)
                  ↓
           Output (hidden_size)

    EXAMPLE WITH NUMBERS:
    Input: [2048] (hidden_size)
    ↓
    gate_proj: [2048] → [8192] (intermediate_size = 4× hidden)
    up_proj:   [2048] → [8192]
    ↓
    GELU(gate) * up = [8192]
    ↓
    down_proj: [8192] → [2048]
    ↓
    Output: [2048]

    WHY EXPAND THEN COMPRESS?
    - Expanding (2048→8192) gives more capacity to learn complex patterns
    - Like spreading out puzzle pieces to see them better
    - Then compress back to original size to fit in the next layer
    """

    def __init__(self, config: GemmaConfig):
        """
        Initialize the MLP layer.

        Args:
            config: Model configuration containing:
                - hidden_size: Size of input/output (e.g., 2048)
                - intermediate_size: Size of middle layer (e.g., 8192)
        """
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size  # e.g., 2048
        self.intermediate_size = (
            config.intermediate_size
        )  # e.g., 8192 (usually 4× hidden)

        # Gate projection: Transforms input to intermediate size
        # This path will be passed through GELU activation
        # bias=False means no additive bias term (common in modern transformers)
        #
        # WHAT IT DOES:
        # For each position, applies: gate_output = gate_proj.weight @ input
        # Shape: [hidden_size, intermediate_size]
        # EXAMPLE: [2048, 8192] - This matrix has 16,777,216 parameters!
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)

        # Up projection: Also transforms input to intermediate size
        # This path keeps the actual content (no activation initially)
        # Will be multiplied with the gated path
        #
        # WHAT IT DOES:
        # For each position, applies: up_output = up_proj.weight @ input
        # Shape: [hidden_size, intermediate_size]
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)

        # Down projection: Compresses back to hidden size
        # Takes the gated, activated intermediate representation
        # and projects it back to the original dimension
        #
        # WHAT IT DOES:
        # For each position, applies: output = down_proj.weight @ intermediate
        # Shape: [intermediate_size, hidden_size]
        # EXAMPLE: [8192, 2048]
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the gated MLP transformation.

        Args:
            x: Input tensor [Batch_Size, Seq_Len, Hidden_Size]
               EXAMPLE: [4, 512, 2048]
               - 4 sequences in the batch
               - 512 tokens per sequence
               - 2048-dimensional embedding per token

        Returns:
            Transformed tensor, same shape as input [Batch_Size, Seq_Len, Hidden_Size]

        STEP-BY-STEP EXAMPLE:
        Let's trace one token through the network:

        Input: x = [0.5, -0.3, 0.8, ..., 0.1]  (2048 numbers)

        Step 1: gate_proj(x)
            Result: gate = [0.2, 0.7, -0.4, ..., 0.3]  (8192 numbers)

        Step 2: GELU(gate)
            GELU smoothly "activates" values (similar to ReLU but smoother)
            Result: gate_activated = [0.13, 0.58, -0.08, ..., 0.21]
            (small values near zero get suppressed, large values pass through)

        Step 3: up_proj(x)
            Result: up = [0.6, -0.2, 0.9, ..., 0.4]  (8192 numbers)

        Step 4: gate_activated * up (element-wise multiplication)
            Result: gated_value = [0.078, -0.116, -0.072, ..., 0.084]  (8192 numbers)
            This is where the "gating" happens - gate controls what passes through!

        Step 5: down_proj(gated_value)
            Result: output = [0.4, -0.1, 0.6, ..., 0.2]  (2048 numbers)

        Final output has same size as input, but is transformed!
        """

        # The entire forward pass in one line!
        # Let's break it down:

        # self.gate_proj(x):
        #   Input: [Batch, Seq, 2048]
        #   Output: [Batch, Seq, 8192]
        #   This creates the "gating signal"

        # nn.functional.gelu(..., approximate="tanh"):
        #   Applies GELU activation to the gate
        #   approximate="tanh" uses a faster approximation:
        #   GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
        #
        #   WHY GELU? It's smoother than ReLU:
        #   - ReLU: if x < 0, output = 0; if x > 0, output = x (sharp corner at 0)
        #   - GELU: Smoothly transitions from ~0 for negative x to ~x for positive x
        #
        #   INTUITION: GELU says "mostly pass positive values, but also let
        #   through some negative values if they're close to zero"

        # self.up_proj(x):
        #   Input: [Batch, Seq, 2048]
        #   Output: [Batch, Seq, 8192]
        #   This creates the "value signal"

        # GELU(gate) * up:
        #   Element-wise multiplication [Batch, Seq, 8192]
        #   The gate controls how much of each value passes through
        #   ANALOGY: Gate is like a volume knob for each dimension

        # self.down_proj(...):
        #   Input: [Batch, Seq, 8192]
        #   Output: [Batch, Seq, 2048]
        #   Compresses back to original size

        return self.down_proj(
            nn.functional.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x)
        )


# ============================================================================
# GROUPED QUERY ATTENTION: MEMORY-EFFICIENT MULTI-HEAD ATTENTION
# ============================================================================
"""
WHAT IS ATTENTION?

Attention is how tokens "look at" other tokens to gather context.

SIMPLE EXAMPLE:
Sentence: "The cat sat on the mat"
When processing "sat", attention helps the model look at:
- "cat" (high attention) - Who is sitting?
- "mat" (high attention) - Where are they sitting?
- "the" (low attention) - Not very important for understanding "sat"

WHAT IS MULTI-HEAD ATTENTION?

Instead of one attention mechanism, we have multiple "heads", each focusing
on different aspects.

ANALOGY: Reading a book with different perspectives:
- Head 1: Focuses on grammar and sentence structure
- Head 2: Focuses on emotional tone
- Head 3: Focuses on factual content
- Head 4: Focuses on relationships between characters

WHAT IS GROUPED QUERY ATTENTION (GQA)?

Traditional Multi-Head Attention:
- 8 query heads, 8 key heads, 8 value heads
- Each query head has its own unique key and value heads

Grouped Query Attention (more efficient):
- 8 query heads, 4 key heads, 4 value heads
- Multiple query heads SHARE the same key-value heads
- Example: Query heads 0,1 share key-value head 0
           Query heads 2,3 share key-value head 1

WHY GQA?
- Uses less memory (fewer key-value heads)
- Faster inference (less computation)
- Nearly same quality (empirically proven)

MEMORY SAVINGS EXAMPLE:
Traditional: 8 heads × (64 dim keys + 64 dim values) = 1024 values to store
GQA:         4 heads × (64 dim keys + 64 dim values) = 512 values to store
50% memory reduction!
"""


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat key/value heads to match the number of query heads.

    This is needed for Grouped Query Attention (GQA) where we have fewer
    key-value heads than query heads.

    EXAMPLE:
    - We have 8 query heads but only 4 key-value heads
    - n_rep = 8 / 4 = 2
    - We need to repeat each key-value head 2 times

    VISUAL EXAMPLE:
    Input key heads:  [K0, K1, K2, K3]
    After repeat (n_rep=2): [K0, K0, K1, K1, K2, K2, K3, K3]
    Now we have 8 key heads to match 8 query heads!

    Args:
        hidden_states: Keys or Values tensor
                      Shape: [Batch, Num_KV_Heads, Seq_Len, Head_Dim]
                      EXAMPLE: [2, 4, 10, 64]

        n_rep: How many times to repeat each head
               EXAMPLE: If 8 query heads and 4 KV heads, n_rep = 8/4 = 2

    Returns:
        Repeated tensor: [Batch, Num_Query_Heads, Seq_Len, Head_Dim]
                        EXAMPLE: [2, 8, 10, 64]

    DETAILED WALKTHROUGH:
    Suppose we have:
    - Batch size = 2
    - Num_KV_Heads = 4
    - Seq_Len = 10 tokens
    - Head_Dim = 64
    - n_rep = 2 (because we have 8 query heads)

    Step 1: Input shape [2, 4, 10, 64]

    Step 2: Add a new dimension after num_heads
            [:, :, None, :, :] inserts dimension at index 2
            Shape: [2, 4, 1, 10, 64]

    Step 3: Expand the new dimension from 1 to n_rep
            .expand(2, 4, 2, 10, 64)
            Now each KV head is duplicated n_rep times
            Shape: [2, 4, 2, 10, 64]

    Step 4: Reshape to merge the repetitions
            .reshape(2, 4*2, 10, 64)
            Shape: [2, 8, 10, 64]
            Now we have 8 KV heads instead of 4!
    """

    # Extract dimensions from input
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape

    # If n_rep is 1, no need to repeat - return as is
    # This happens when num_query_heads == num_key_value_heads
    # (traditional multi-head attention, not grouped)
    if n_rep == 1:
        return hidden_states

    # Repeat the key-value heads
    #
    # Step-by-step shape transformation:
    # 1. hidden_states: [batch, num_kv_heads, slen, head_dim]
    #
    # 2. [:, :, None, :, :]: Insert new dimension at index 2
    #    Shape: [batch, num_kv_heads, 1, slen, head_dim]
    #
    # 3. .expand(batch, num_kv_heads, n_rep, slen, head_dim):
    #    Repeat along the new dimension
    #    Shape: [batch, num_kv_heads, n_rep, slen, head_dim]
    #
    #    WHAT EXPAND DOES:
    #    It doesn't copy data, just creates a view that "pretends" the
    #    dimension is repeated. Memory efficient!
    #
    #    EXAMPLE with n_rep=2:
    #    If KV_head_0 has value X, after expand we have:
    #    [X, X] (same X, repeated 2 times)
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )

    # Reshape to merge the num_kv_heads and n_rep dimensions
    #
    # .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    #
    # EXAMPLE:
    # Before: [2, 4, 2, 10, 64]
    #         batch=2, num_kv_heads=4, n_rep=2, slen=10, head_dim=64
    # After:  [2, 8, 10, 64]
    #         batch=2, num_query_heads=8, slen=10, head_dim=64
    #
    # The 4 KV heads, each repeated 2 times, become 8 heads total
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


# ============================================================================
# MULTI-HEAD ATTENTION: THE CORE OF TRANSFORMER
# ============================================================================


class GemmaAttention(nn.Module):
    """
    Multi-Head Attention with Grouped Query Attention (GQA) and Rotary Embeddings.

    This is the most important component of the transformer. It allows each token
    to "attend to" (gather information from) other tokens in the sequence.

    COMPLETE WALKTHROUGH WITH EXAMPLE:

    Let's process the sentence: "The cat sat"
    Suppose we're at the word "sat" and want to understand its context.

    STEP 1: Project to Queries, Keys, Values
        "sat" embedding → Q (what am I looking for?)
        "The" embedding → K (what do I offer?), V (my content)
        "cat" embedding → K, V
        "sat" embedding → K, V

    STEP 2: Apply Rotary Position Encoding
        Rotate Q and K based on position (1st, 2nd, 3rd word)
        This encodes: "The" is 2 positions before "sat"

    STEP 3: Compute Attention Scores
        Q·K tells us how much "sat" should attend to each word:
        - "The": score = 0.2 (low)
        - "cat": score = 0.9 (high!) - The subject doing the sitting
        - "sat": score = 0.5 (medium) - Looking at itself

    STEP 4: Softmax to get weights
        Scores → probabilities that sum to 1.0:
        - "The": 0.1
        - "cat": 0.6
        - "sat": 0.3

    STEP 5: Weighted sum of Values
        output = 0.1×V_The + 0.6×V_cat + 0.3×V_sat
        Result: "sat" now contains mostly information from "cat"!

    This happens for EVERY word, in PARALLEL, across MULTIPLE heads!
    """

    def __init__(self, config: GemmaConfig, layer_idx: Optional[int] = None):
        """
        Initialize the attention layer.

        Args:
            config: Model configuration
            layer_idx: Which layer this attention is in (0, 1, 2, ...)
                      Used for KV-cache indexing

        ARCHITECTURE SETUP:
        We create 4 linear projections:
        1. Q projection: input → queries
        2. K projection: input → keys
        3. V projection: input → values
        4. O projection: attention output → final output
        """
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        # Hyperparameters from config
        self.attention_dropout = config.attention_dropout  # Usually 0.0 (no dropout)
        self.hidden_size = config.hidden_size  # e.g., 2048
        self.num_heads = config.num_attention_heads  # e.g., 8
        self.head_dim = config.head_dim  # e.g., 256
        self.num_key_value_heads = config.num_key_value_heads  # e.g., 4 (for GQA)

        # How many query heads share each key-value head
        # EXAMPLE: 8 query heads / 4 KV heads = 2 query heads per KV head
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        self.max_position_embeddings = config.max_position_embeddings  # e.g., 8192
        self.rope_theta = config.rope_theta  # e.g., 10000.0

        # Causal masking means we can only attend to previous tokens
        # EXAMPLE: When processing word 3, can only see words 0, 1, 2
        # This is crucial for language modeling (predicting next token)
        self.is_causal = True

        # Sanity check: hidden_size must be divisible by num_heads
        # Because: hidden_size = num_heads × head_dim
        # EXAMPLE: 2048 = 8 × 256 ✓
        assert self.hidden_size % self.num_heads == 0

        # Query projection: Maps input to query space
        # Input: [Batch, Seq, Hidden_Size]
        # Output: [Batch, Seq, Num_Heads × Head_Dim]
        #
        # WHY THIS SIZE?
        # We have Num_Heads, each with dimension Head_Dim
        # Total size: Num_Heads × Head_Dim = Hidden_Size
        #
        # EXAMPLE: 8 heads × 256 dim = 2048
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,  # Usually False
        )

        # Key projection: Maps input to key space
        # Output: [Batch, Seq, Num_KV_Heads × Head_Dim]
        #
        # Note: Num_KV_Heads < Num_Heads for GQA
        # EXAMPLE: 4 KV heads × 256 dim = 1024 (less than 2048!)
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )

        # Value projection: Maps input to value space
        # Same size as keys (both use num_key_value_heads)
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )

        # Output projection: Maps concatenated attention outputs back to hidden size
        # Input: [Batch, Seq, Num_Heads × Head_Dim]
        # Output: [Batch, Seq, Hidden_Size]
        #
        # WHY?
        # After attention, we have output from all heads concatenated.
        # We need to project back to hidden_size to match the residual connection.
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias
        )

        # Rotary position embeddings
        # This handles encoding positional information via rotation
        self.rotary_emb = GemmaRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        kv_cache: Optional[KVCache] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply multi-head attention.

        Args:
            hidden_states: Input embeddings [Batch_Size, Seq_Len, Hidden_Size]
                          EXAMPLE: [4, 512, 2048]
                          - Processing 4 sequences
                          - Each has 512 tokens
                          - Each token is 2048-dim vector

            attention_mask: Mask to prevent attending to certain positions
                           Shape: [Batch_Size, 1, Seq_Len_Q, Seq_Len_K]
                           Values: 0 (attend) or large negative (don't attend)

            position_ids: Position index for each token [Batch_Size, Seq_Len]
                         EXAMPLE: [[0, 1, 2, 3, ..., 511]]

            kv_cache: Optional cache for efficient generation

        Returns:
            Tuple of (attention_output, None)
            attention_output: [Batch_Size, Seq_Len, Hidden_Size]

        COMPLETE EXAMPLE WALKTHROUGH:
        Let's trace the processing of "The cat sat" (3 tokens):

        Input: hidden_states = [1, 3, 2048]  (batch=1, seq=3, hidden=2048)
        """

        # Extract batch size and sequence length from input
        # bsz = batch size (how many sequences we're processing)
        # q_len = query length (how many tokens in current input)
        # _ = hidden dimension (we don't need this variable)
        #
        # EXAMPLE: For input [4, 512, 2048]
        # bsz = 4, q_len = 512
        bsz, q_len, _ = hidden_states.size()

        # ====================================================================
        # STEP 1: PROJECT TO QUERIES, KEYS, VALUES
        # ====================================================================

        # Project input to query space
        # Input: [4, 512, 2048]
        # Output: [4, 512, 2048] (same size because num_heads × head_dim = hidden_size)
        #
        # WHAT THIS DOES:
        # For each token, creates a "query" vector representing
        # "what information am I looking for?"
        #
        # EXAMPLE for token "sat":
        # input = [0.5, -0.3, 0.8, ..., 0.1]  (2048 numbers)
        # query = [0.2, 0.7, -0.4, ..., 0.3]  (2048 numbers, transformed)
        query_states = self.q_proj(hidden_states)

        # Project input to key space
        # Input: [4, 512, 2048]
        # Output: [4, 512, 1024] (smaller! only 4 KV heads × 256 dim = 1024)
        #
        # WHAT THIS DOES:
        # For each token, creates a "key" vector representing
        # "what information do I have to offer?"
        #
        # Keys will be compared with queries via dot product
        key_states = self.k_proj(hidden_states)

        # Project input to value space
        # Input: [4, 512, 2048]
        # Output: [4, 512, 1024] (same size as keys)
        #
        # WHAT THIS DOES:
        # For each token, creates a "value" vector representing
        # "what is my actual content?"
        #
        # Values will be weighted and summed based on attention scores
        value_states = self.v_proj(hidden_states)

        # ====================================================================
        # STEP 2: RESHAPE FOR MULTI-HEAD PROCESSING
        # ====================================================================

        # Reshape queries to separate out the heads
        #
        # Before: [Batch=4, Seq=512, Total_Q_Dim=2048]
        # Step 1: .view(bsz, q_len, num_heads, head_dim)
        #         → [4, 512, 8, 256]
        #         Split the 2048 into 8 heads of 256 each
        #
        # Step 2: .transpose(1, 2)
        #         → [4, 8, 512, 256]
        #         Move heads dimension before sequence dimension
        #
        # WHY?
        # Each head should process the sequence independently.
        # Shape [Batch, Heads, Seq, Dim] allows parallel processing per head.
        #
        # ANALOGY: Organizing students into groups
        # Before: All 512 students in one room
        # After: 8 groups of students, each group works independently
        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Reshape keys to separate out the heads
        # Before: [4, 512, 1024]
        # After: [4, 4, 512, 256]  (only 4 heads because num_key_value_heads=4)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        # Reshape values to separate out the heads
        # Before: [4, 512, 1024]
        # After: [4, 4, 512, 256]
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        # ====================================================================
        # STEP 3: APPLY ROTARY POSITION EMBEDDINGS
        # ====================================================================

        # Position IDs must be provided for rotary embeddings
        if position_ids is None:
            raise ValueError("position_ids must be provided")

        # Get cosine and sine values for rotation
        # These are based on each token's position in the sequence
        #
        # Input: value_states (just for device/dtype reference)
        #        position_ids: [Batch=4, Seq=512]
        #                     [[0, 1, 2, 3, ..., 511],  ← sequence 1 positions
        #                      [0, 1, 2, 3, ..., 511],  ← sequence 2 positions
        #                      [0, 1, 2, 3, ..., 511],  ← sequence 3 positions
        #                      [0, 1, 2, 3, ..., 511]]  ← sequence 4 positions
        #
        # Output: cos, sin: [Batch=4, Seq=512, Head_Dim=256]
        #
        # WHAT THESE ARE:
        # For each position and dimension, we get cos(θ) and sin(θ)
        # where θ depends on position and dimension index
        cos, sin = self.rotary_emb(value_states, position_ids, seq_len=None)

        # Apply rotation to queries and keys
        # This encodes positional information directly into Q and K
        #
        # WHY NOT VALUES?
        # Position information is captured in how we compute attention scores (Q·K).
        # Values represent content, which doesn't need position encoding.
        #
        # RESULT:
        # query_states: [4, 8, 512, 256] (rotated based on position)
        # key_states: [4, 4, 512, 256] (rotated based on position)
        #
        # MAGIC: When we compute Q·K, tokens at different relative positions
        # will have different attention scores based on their rotation!
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        # ====================================================================
        # STEP 4: USE KV-CACHE IF PROVIDED
        # ====================================================================

        # If we're doing generation (one token at a time), use the cache
        if kv_cache is not None and self.layer_idx is not None:
            # Update cache with new keys and values
            # Returns ALL keys and values (old + new)
            #
            # EXAMPLE during generation:
            # Turn 1: Cache is empty, we process "The cat sat"
            #         Cache stores keys/values for all 3 tokens
            # Turn 2: We process new token "on"
            #         Cache has 3 tokens, we add 1 more → 4 total
            #         key_states: [Batch=1, Heads=4, Seq=4, Dim=256]
            # Turn 3: We process "the"
            #         Cache has 4, add 1 → 5 total
            #         key_states: [Batch=1, Heads=4, Seq=5, Dim=256]
            #
            # This way we don't recompute keys/values for previous tokens!
            key_states, value_states = kv_cache.update(
                key_states, value_states, self.layer_idx
            )

        # ====================================================================
        # STEP 5: REPEAT KEY-VALUE HEADS (FOR GQA)
        # ====================================================================

        # We have 8 query heads but only 4 key-value heads
        # Repeat each KV head to match the number of query heads
        #
        # Before: key_states [4, 4, 512, 256]
        # After:  key_states [4, 8, 512, 256]
        #
        # HOW?
        # num_key_value_groups = num_heads / num_kv_heads = 8 / 4 = 2
        # Each KV head is repeated 2 times
        #
        # EXAMPLE:
        # Original KV heads: [K0, K1, K2, K3]
        # After repeat: [K0, K0, K1, K1, K2, K2, K3, K3]
        #
        # Now query heads 0,1 use K0, query heads 2,3 use K1, etc.
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # ====================================================================
        # STEP 6: COMPUTE ATTENTION SCORES
        # ====================================================================

        # Compute attention scores: Q @ K^T
        #
        # query_states: [Batch=4, Heads=8, Seq_Q=512, Dim=256]
        # key_states:   [Batch=4, Heads=8, Seq_K=512, Dim=256]
        # key_states.transpose(2, 3): [Batch=4, Heads=8, Dim=256, Seq_K=512]
        #
        # Matrix multiplication:
        # [4, 8, 512, 256] @ [4, 8, 256, 512] → [4, 8, 512, 512]
        #
        # RESULT: attn_weights[b, h, i, j] = similarity between query_i and key_j
        #
        # EXAMPLE for one head:
        #           K_0   K_1   K_2  (keys for "The", "cat", "sat")
        #    Q_0  [ 0.8   0.3   0.5 ]  ← Query for "The"
        #    Q_1  [ 0.2   0.9   0.4 ]  ← Query for "cat"
        #    Q_2  [ 0.1   0.7   0.6 ]  ← Query for "sat"
        #
        # Q_2 (sat) has high score with K_1 (cat), meaning "sat" attends to "cat"!
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3))

        # Scale by sqrt(head_dim) for numerical stability
        #
        # WHY?
        # Without scaling, dot products grow with dimension size.
        # For large dimensions, softmax becomes too peaked (almost one-hot).
        #
        # MATH:
        # If vectors are random with mean 0 and variance 1:
        # - Dot product of two 256-dim vectors has variance 256
        # - After dividing by √256 = 16, variance becomes 256/256 = 1
        #
        # This keeps attention scores in a reasonable range!
        attn_weights = attn_weights / math.sqrt(self.head_dim)

        # ====================================================================
        # STEP 7: APPLY ATTENTION MASK
        # ====================================================================

        # The attention mask prevents attending to certain positions
        #
        # CAUSAL MASK (for language modeling):
        # Token at position i can only attend to positions 0...i
        #
        # EXAMPLE mask for 3 tokens:
        #     0    1    2
        # 0 [ 0   -∞   -∞ ]  ← Token 0 can only see itself
        # 1 [ 0    0   -∞ ]  ← Token 1 can see tokens 0,1
        # 2 [ 0    0    0 ]  ← Token 2 can see all tokens 0,1,2
        #
        # When we add this to attention scores, the -∞ positions
        # become -∞, and softmax converts them to probability 0!
        assert attention_mask is not None
        attn_weights = attn_weights + attention_mask

        # ====================================================================
        # STEP 8: SOFTMAX TO GET ATTENTION PROBABILITIES
        # ====================================================================

        # Convert scores to probabilities using softmax
        #
        # BEFORE softmax (example for token 2, "sat"):
        # Scores: [0.5, 2.3, 1.8]  (how much to attend to each token)
        #
        # AFTER softmax:
        # Probabilities: [0.09, 0.55, 0.36]  (normalized, sum to 1.0)
        #
        # INTERPRETATION:
        # When processing "sat", pay:
        # - 9% attention to "The"
        # - 55% attention to "cat" (highest!)
        # - 36% attention to "sat" (itself)
        #
        # dim=-1 means softmax along the last dimension (across all keys)
        # dtype=torch.float32 for numerical precision
        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)

        # Apply dropout (randomly zero out some attention weights)
        # WHY?
        # During training, this prevents overfitting to specific attention patterns
        # During inference, dropout is disabled (self.training=False)
        #
        # EXAMPLE with p=0.1:
        # Original: [0.09, 0.55, 0.36]
        # After dropout: [0.0, 0.61, 0.40]  (first one dropped, others rescaled)
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.attention_dropout, training=self.training
        )

        # ====================================================================
        # STEP 9: APPLY ATTENTION WEIGHTS TO VALUES
        # ====================================================================

        # Weighted sum of values based on attention probabilities
        #
        # attn_weights: [Batch=4, Heads=8, Seq_Q=512, Seq_K=512]
        # value_states: [Batch=4, Heads=8, Seq_K=512, Dim=256]
        #
        # Matrix multiplication:
        # [4, 8, 512, 512] @ [4, 8, 512, 256] → [4, 8, 512, 256]
        #
        # WHAT THIS COMPUTES:
        # For each query position, sum the values weighted by attention:
        # output[i] = Σ(attn_weights[i,j] × value[j])
        #
        # EXAMPLE for token "sat" (position 2):
        # attention weights: [0.09, 0.55, 0.36]
        # values: [V_The, V_cat, V_sat]
        # output = 0.09×V_The + 0.55×V_cat + 0.36×V_sat
        #
        # Result: "sat" embedding now contains mostly information from "cat"!
        attn_output = torch.matmul(attn_weights, value_states)

        # Sanity check: ensure output shape is correct
        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        # ====================================================================
        # STEP 10: RESHAPE AND PROJECT OUTPUT
        # ====================================================================

        # Transpose to put sequence dimension before heads
        # Before: [4, 8, 512, 256]  (Batch, Heads, Seq, Dim)
        # After:  [4, 512, 8, 256]  (Batch, Seq, Heads, Dim)
        #
        # .contiguous() ensures memory is laid out properly for next operation
        attn_output = attn_output.transpose(1, 2).contiguous()

        # Concatenate all heads together
        # Before: [4, 512, 8, 256]
        # After:  [4, 512, 2048]  (8 heads × 256 dim = 2048)
        #
        # .view(bsz, q_len, -1) reshapes:
        # -1 means "infer this dimension" = 8×256 = 2048
        attn_output = attn_output.view(bsz, q_len, -1)

        # Final projection back to hidden size
        # This mixes information from all heads together
        #
        # Input:  [4, 512, 2048]
        # Output: [4, 512, 2048]
        #
        # WHY?
        # Each head learned different aspects. The output projection
        # combines these aspects into a unified representation.
        attn_output = self.o_proj(attn_output)

        # Return the attention output and None (for compatibility)
        # The None is a placeholder for attention weights (which we don't return)
        return attn_output, None


# ============================================================================
# DECODER LAYER: ONE COMPLETE TRANSFORMER BLOCK
# ============================================================================
"""
WHAT IS A DECODER LAYER?

A decoder layer is one complete "processing step" in the transformer.
The full model stacks many of these layers (e.g., 18 layers).

STRUCTURE:
1. Self-Attention: Tokens gather information from other tokens
2. Feed-Forward: Each token individually "thinks" about what it learned

Both steps use residual connections and normalization.

RESIDUAL CONNECTIONS - WHY?

PROBLEM: In deep networks, gradients can vanish (become too small)
SOLUTION: Add the input directly to the output

Without residual: output = F(input)
With residual: output = input + F(input)

ANALOGY: Like editing a document vs. rewriting from scratch
- Without residual: Completely rewrite the document (risky!)
- With residual: Make small edits to improve it (safer!)

PRE-NORMALIZATION vs POST-NORMALIZATION:

Old approach (post-norm): 
    output = Norm(input + Attention(input))

New approach (pre-norm, what we use):
    output = input + Attention(Norm(input))

WHY PRE-NORM?
- More stable training (gradients flow better)
- Can train deeper models without tricks
- The norm happens BEFORE the transformation

COMPLETE FLOW THROUGH ONE LAYER:

Input: [Batch=4, Seq=512, Hidden=2048]
    ↓
1. Save as residual_1
    ↓
2. RMSNorm (normalize)
    ↓
3. Self-Attention (gather context)
    ↓
4. Add residual_1 (residual connection)
    ↓
5. Save as residual_2
    ↓
6. RMSNorm (normalize again)
    ↓
7. MLP (feed-forward network)
    ↓
8. Add residual_2 (residual connection)
    ↓
Output: [Batch=4, Seq=512, Hidden=2048]

Each layer refines the representation!
"""


class GemmaDecoderLayer(nn.Module):
    """
    One transformer decoder layer with self-attention and feed-forward network.

    This is the building block of the transformer. The full model stacks
    multiple decoder layers (e.g., 18 of them) to progressively refine
    the token representations.

    ARCHITECTURE:
        Input
          ↓
        ┌─────────────────────┐
        │  input_layernorm    │ ← Normalize before attention
        └─────────────────────┘
          ↓
        ┌─────────────────────┐
        │  self_attn          │ ← Multi-head attention
        └─────────────────────┘
          ↓
        Add residual (skip connection)
          ↓
        ┌─────────────────────┐
        │ post_attention_norm │ ← Normalize before MLP
        └─────────────────────┘
          ↓
        ┌─────────────────────┐
        │  mlp                │ ← Feed-forward network
        └─────────────────────┘
          ↓
        Add residual (skip connection)
          ↓
        Output
    """

    def __init__(self, config: GemmaConfig, layer_idx: int):
        """
        Initialize one decoder layer.

        Args:
            config: Model configuration
            layer_idx: Which layer this is (0 for first, 1 for second, etc.)
                      This is important for KV-cache indexing

        COMPONENTS:
        1. Self-attention: Allows tokens to gather info from other tokens
        2. MLP: Processes each token independently
        3. Two normalization layers: Stabilize activations before each component
        """
        super().__init__()
        self.hidden_size = config.hidden_size

        # Self-attention layer
        # "Self" means tokens attend to tokens in the same sequence
        # (as opposed to "cross-attention" where two sequences interact)
        self.self_attn = GemmaAttention(config=config, layer_idx=layer_idx)

        # Feed-forward network (MLP)
        # Processes each token independently (no interaction between tokens)
        self.mlp = GemmaMLP(config)

        # Normalization before self-attention
        # Normalizes the input before it enters the attention mechanism
        # This stabilizes training and improves gradient flow
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Normalization before MLP
        # Applied after attention and before the feed-forward network
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        """
        Process input through one decoder layer.

        Args:
            hidden_states: Input embeddings [Batch_Size, Seq_Len, Hidden_Size]
                          EXAMPLE: [4, 512, 2048]

            attention_mask: Mask for attention mechanism
                           Prevents attending to certain positions

            position_ids: Position of each token (for rotary embeddings)
                         EXAMPLE: [[0, 1, 2, ..., 511]]

            kv_cache: Optional cache for efficient generation

        Returns:
            Transformed hidden states, same shape as input

        DETAILED WALKTHROUGH:

        Let's trace one token through this layer:
        Initial token embedding: [0.5, -0.3, 0.8, 0.1, ..., 0.2]  (2048 numbers)
        """

        # ====================================================================
        # PART 1: SELF-ATTENTION WITH RESIDUAL CONNECTION
        # ====================================================================

        # Save input for residual connection
        # This is the "skip connection" that adds input directly to output
        #
        # WHY?
        # If attention learns identity (no change), gradient still flows
        # If attention learns something useful, it adds to the input
        #
        # ANALOGY: Making edits to a document instead of rewriting it
        # residual = original document
        # We'll add our edits to it later
        residual = hidden_states

        # Normalize the input before attention
        # Input:  [4, 512, 2048]
        # Output: [4, 512, 2048] (same shape, but normalized)
        #
        # WHAT NORMALIZATION DOES:
        # Before: values might be [-10, 0.5, 100, -3, ...]  (wild range!)
        # After:  values are [−0.8, 0.1, 1.2, -0.3, ...]    (controlled range)
        #
        # WHY NORMALIZE?
        # - Prevents values from exploding or vanishing
        # - Makes training more stable
        # - Each layer gets input in a predictable range
        hidden_states = self.input_layernorm(hidden_states)

        # Apply self-attention
        # The normalized hidden states go through attention mechanism
        #
        # Input:  [4, 512, 2048] (normalized)
        # Output: [4, 512, 2048] (contextualized)
        #
        # WHAT HAPPENS:
        # Each token gathers information from other tokens
        # EXAMPLE: "The cat sat" → after attention:
        # - "sat" now contains info about "cat" (who is sitting?)
        # - "cat" now contains info about "The" (which cat?)
        #
        # We ignore the second return value (which would be attention weights)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            kv_cache=kv_cache,
        )

        # Add the residual (skip connection)
        # This is the key to deep networks working!
        #
        # residual: [4, 512, 2048]  (original input)
        # hidden_states: [4, 512, 2048]  (attention output)
        # Result: [4, 512, 2048]  (sum of both)
        #
        # MATHEMATICAL FORMULA:
        # output = input + Attention(Normalize(input))
        #
        # WHY ADD?
        # - Gradient flows through both paths (residual + attention)
        # - If attention learns nothing useful, it can output zeros
        # - Model can learn incrementally (small changes to input)
        #
        # ANALOGY: Original document + edits = improved document
        hidden_states = residual + hidden_states

        # ====================================================================
        # PART 2: FEED-FORWARD NETWORK WITH RESIDUAL CONNECTION
        # ====================================================================

        # Save the current state as new residual
        # This is the output from attention + first residual
        # Now we'll do the same pattern again for the MLP
        residual = hidden_states

        # Normalize before MLP
        # Input:  [4, 512, 2048]
        # Output: [4, 512, 2048] (normalized)
        #
        # EXAMPLE:
        # Before: [1.5, -0.8, 2.3, ..., -1.2]
        # After:  [0.6, -0.3, 0.9, ..., -0.5]
        #
        # Each token is normalized independently
        hidden_states = self.post_attention_layernorm(hidden_states)

        # Apply feed-forward network (MLP)
        # Input:  [4, 512, 2048]
        # Output: [4, 512, 2048]
        #
        # WHAT HAPPENS:
        # Each token is processed independently (no cross-token interaction)
        # The MLP "thinks" about what each token learned from attention
        #
        # PROCESS:
        # 1. Expand: 2048 → 8192 (gives more capacity)
        # 2. Non-linear activation (GELU)
        # 3. Gating mechanism (multiply two paths)
        # 4. Compress: 8192 → 2048 (back to original size)
        #
        # ANALOGY: Each student individually processes what they learned
        # from the group discussion (attention)
        hidden_states = self.mlp(hidden_states)

        # Add the second residual connection
        # residual: [4, 512, 2048]  (input to MLP)
        # hidden_states: [4, 512, 2048]  (MLP output)
        # Result: [4, 512, 2048]  (sum)
        #
        # COMPLETE FORMULA FOR THIS LAYER:
        # x1 = x0 + Attention(Norm(x0))
        # x2 = x1 + MLP(Norm(x1))
        #
        # The model progressively refines the representation!
        hidden_states = residual + hidden_states

        # Return the final output of this decoder layer
        # This will become the input to the next decoder layer
        # (or the final output if this is the last layer)
        return hidden_states


# ============================================================================
# GEMMA MODEL: STACK OF DECODER LAYERS
# ============================================================================
"""
THE COMPLETE LANGUAGE MODEL ARCHITECTURE

The GemmaModel is the core transformer that stacks multiple decoder layers.

STRUCTURE:
    Token IDs (e.g., [15, 234, 89, ...])
        ↓
    Embedding Layer (converts IDs to vectors)
        ↓
    Scale by sqrt(hidden_size)
        ↓
    Decoder Layer 1
        ↓
    Decoder Layer 2
        ↓
    ...
        ↓
    Decoder Layer N
        ↓
    Final Normalization
        ↓
    Output embeddings

EXAMPLE WITH NUMBERS:
Input: "The cat sat" → token IDs [15, 234, 89]
    ↓
Embeddings: [[0.1, 0.5, ..., 0.3],   ← "The"
             [0.2, -0.1, ..., 0.4],  ← "cat"
             [0.3, 0.2, ..., -0.1]]  ← "sat"
    (each token → 2048-dim vector)
    ↓
Scale by sqrt(2048) ≈ 45.25
    ↓
Pass through 18 decoder layers
    (each layer refines the representation)
    ↓
Final normalized output

Each layer makes the representations richer and more contextualized!
"""


class GemmaModel(nn.Module):
    """
    The core Gemma transformer model.

    This stacks multiple decoder layers and handles:
    1. Converting token IDs to embeddings
    2. Processing through all decoder layers
    3. Final normalization

    INPUT: Token IDs [Batch, Seq_Len]
    OUTPUT: Contextualized embeddings [Batch, Seq_Len, Hidden_Size]
    """

    def __init__(self, config: GemmaConfig):
        """
        Initialize the Gemma model.

        Args:
            config: Model configuration with all hyperparameters

        WHAT WE CREATE:
        1. Embedding layer: Converts token IDs to vectors
        2. Stack of decoder layers: Refines representations
        3. Final normalization: Stabilizes output
        """
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        # Token embedding layer
        # This is a lookup table: token ID → embedding vector
        #
        # EXAMPLE:
        # vocab_size = 257152 (number of possible tokens)
        # hidden_size = 2048 (size of each embedding)
        #
        # The embedding table has shape [257152, 2048]
        # - Row 0: embedding for token 0
        # - Row 1: embedding for token 1
        # - Row 15: embedding for token 15 (e.g., "The")
        # - Row 234: embedding for token 234 (e.g., "cat")
        #
        # When we input token ID 15, we get the 15th row: a 2048-dim vector
        #
        # padding_idx: If a token ID equals padding_idx, the embedding is zeros
        # This is useful for padded sequences
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )

        # Stack of decoder layers
        # We create num_hidden_layers decoder layers (e.g., 18)
        # Each layer is independent but they share the same architecture
        #
        # EXAMPLE with 3 layers:
        # layers = [
        #     GemmaDecoderLayer(config, layer_idx=0),
        #     GemmaDecoderLayer(config, layer_idx=1),
        #     GemmaDecoderLayer(config, layer_idx=2),
        # ]
        #
        # Input flows through layer 0, then layer 1, then layer 2
        # Each layer refines the representation further
        #
        # ANALOGY: Like editing a document multiple times
        # - Layer 0: First draft improvements
        # - Layer 1: Second round of edits
        # - Layer 2: Final polish
        self.layers = nn.ModuleList(
            [
                GemmaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # Final normalization layer
        # After all decoder layers, we normalize one last time
        # This ensures the output has stable magnitudes
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self):
        """
        Return the embedding layer.

        WHY THIS METHOD?
        Other parts of the model (like PaliGemma) need access to the
        embedding layer to embed text tokens.

        Returns:
            The embedding layer (nn.Embedding)
        """
        return self.embed_tokens

    def forward(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.FloatTensor:
        """
        Process inputs through the entire model.

        NOTE: We take inputs_embeds (already embedded tokens), not token IDs.
        This is because PaliGemma merges image and text embeddings before
        passing them to this model.

        Args:
            attention_mask: Mask for attention [Batch, 1, Seq_Len, Seq_Len]
                           0 = attend, large negative = don't attend

            position_ids: Position of each token [Batch, Seq_Len]
                         EXAMPLE: [[0, 1, 2, 3, ..., 511]]

            inputs_embeds: Already embedded tokens [Batch, Seq_Len, Hidden_Size]
                          EXAMPLE: [4, 512, 2048]
                          WHY EMBEDS NOT IDS?
                          Because PaliGemma merges image + text embeddings

            kv_cache: Optional cache for generation

        Returns:
            Final hidden states [Batch, Seq_Len, Hidden_Size]

        COMPLETE EXAMPLE:
        Input: "The cat sat" already embedded
        inputs_embeds = [
            [0.1, 0.5, ..., 0.3],   ← "The"
            [0.2, -0.1, ..., 0.4],  ← "cat"
            [0.3, 0.2, ..., -0.1]   ← "sat"
        ]  Shape: [1, 3, 2048]
        """

        # Get the hidden states from input embeddings
        # In this model, inputs_embeds is REQUIRED (must not be None)
        #
        # WHY?
        # For PaliGemma, we merge image and text embeddings before this model,
        # so we always pass pre-computed embeddings, not token IDs
        hidden_states = inputs_embeds

        # Ensure inputs_embeds was provided
        if hidden_states is None:
            raise ValueError(
                "inputs_embeds must be provided for GemmaModel forward pass."
            )

        # Scale the embeddings by sqrt(hidden_size)
        #
        # EXAMPLE: hidden_size = 2048
        # sqrt(2048) ≈ 45.25
        #
        # If embedding value is 0.5, after scaling: 0.5 × 45.25 = 22.625
        #
        # WHY SCALE?
        # 1. Matches the scale of position embeddings (used in RoPE)
        # 2. Prevents embeddings from being too small relative to other components
        # 3. Standard practice in transformer models
        #
        # TECHNICAL NOTE:
        # We create a scalar tensor (normalizer) and multiply element-wise
        # The dtype matches hidden_states for precision
        normalizer = torch.tensor(
            self.config.hidden_size**0.5,  # sqrt(hidden_size)
            dtype=hidden_states.dtype,  # Match input dtype
        )
        hidden_states = hidden_states * normalizer

        # Process through all decoder layers sequentially
        #
        # FLOW:
        # Layer 0: input → [attention + MLP] → output_0
        # Layer 1: output_0 → [attention + MLP] → output_1
        # Layer 2: output_1 → [attention + MLP] → output_2
        # ...
        # Layer 17: output_16 → [attention + MLP] → output_17
        #
        # Each layer refines and enriches the representation
        #
        # EXAMPLE TRANSFORMATION (conceptual):
        # Layer 0: Basic word meanings
        # Layer 1: Simple grammatical relationships
        # Layer 2: Sentence structure
        # Layer 3-5: Semantic relationships
        # Layer 6-10: Complex reasoning
        # Layer 11-17: Refined contextual understanding
        for decoder_layer in self.layers:
            # Pass through this layer
            # Input:  [Batch, Seq_Len, Hidden_Size]
            # Output: [Batch, Seq_Len, Hidden_Size] (same shape, refined)
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                kv_cache=kv_cache,
            )

        # Apply final normalization
        #
        # After all layers, we normalize one last time
        # This ensures stable magnitudes before the output projection
        #
        # Input:  [Batch, Seq_Len, Hidden_Size]
        # Output: [Batch, Seq_Len, Hidden_Size] (normalized)
        #
        # EXAMPLE:
        # Before: [[2.5, -1.8, 3.2, ...], [1.9, -2.1, 2.8, ...], ...]
        # After:  [[0.8, -0.5, 1.1, ...], [0.6, -0.7, 0.9, ...], ...]
        hidden_states = self.norm(hidden_states)

        # Return the final hidden states
        # These will be projected to vocabulary logits in GemmaForCausalLM
        return hidden_states


# ============================================================================
# LANGUAGE MODEL HEAD: CONVERTING HIDDEN STATES TO PREDICTIONS
# ============================================================================
"""
FROM EMBEDDINGS TO PREDICTIONS

The GemmaModel outputs embeddings for each token: [Batch, Seq, Hidden_Size]
But we need predictions: "What's the next token?"

The language model head converts embeddings to logits (scores) for each
token in the vocabulary.

EXAMPLE:
Hidden state for last token: [0.5, -0.3, 0.8, ..., 0.1]  (2048 numbers)
    ↓
Linear projection (lm_head)
    ↓
Logits: [0.1, 0.5, 2.3, 0.8, ..., 0.2]  (257152 numbers)
         ↑    ↑    ↑    ↑
         |    |    |    |
    token0 token1 token2 token3 ...

The highest score (2.3 for token2) is the predicted next token!

WEIGHT TYING - SHARING PARAMETERS

The embedding layer converts token IDs → vectors
The lm_head converts vectors → token scores

These are inverse operations! So we share their weights:
- Embedding: token_id → vector (lookup row in weight matrix)
- LM head: vector → scores (multiply by weight matrix)

WHY SHARE?
1. Reduces parameters (no separate lm_head weights)
2. Improves performance (embeddings and predictions use same space)
3. Makes sense theoretically (symmetric operations)
"""


class GemmaForCausalLM(nn.Module):
    """
    Gemma model with a language modeling head for next-token prediction.

    "Causal" means we predict the next token based only on previous tokens,
    not future tokens. This is standard for text generation.

    ARCHITECTURE:
        Token IDs or Embeddings
            ↓
        GemmaModel (transformer)
            ↓
        Hidden states [Batch, Seq, Hidden_Size]
            ↓
        lm_head (linear projection)
            ↓
        Logits [Batch, Seq, Vocab_Size]
            ↓
        Softmax → Probabilities
            ↓
        Sample or Argmax → Next token
    """

    def __init__(self, config: GemmaConfig):
        """
        Initialize the language model.

        Args:
            config: Model configuration

        COMPONENTS:
        1. model: The core Gemma transformer
        2. lm_head: Projects hidden states to vocabulary logits
        """
        super().__init__()
        self.config = config

        # The core transformer model
        # Takes embeddings → outputs contextualized hidden states
        self.model = GemmaModel(config)

        self.vocab_size = config.vocab_size

        # Language modeling head
        # Projects hidden states to vocabulary scores
        #
        # Input dimension: hidden_size (e.g., 2048)
        # Output dimension: vocab_size (e.g., 257152)
        #
        # WHAT IT DOES:
        # For each token position, computes a score for every possible next token
        #
        # EXAMPLE:
        # Input: [0.5, -0.3, 0.8, ..., 0.1]  (2048 numbers, one hidden state)
        # Output: [0.1, 0.5, 2.3, ..., 0.2]  (257152 numbers, one per token)
        #
        # The highest score indicates the most likely next token
        #
        # bias=False: No bias term (common in modern transformers)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def get_input_embeddings(self):
        """
        Get the embedding layer from the model.

        Returns:
            The embedding layer (used to convert token IDs to vectors)
        """
        return self.model.embed_tokens

    def tie_weights(self):
        """
        Tie the weights of the embedding layer and the lm_head.

        WHAT THIS DOES:
        Makes lm_head.weight point to the same tensor as embed_tokens.weight
        Instead of two separate weight matrices, we use one shared matrix

        WHY?
        1. Parameter efficiency: Saves ~500M parameters!
           (vocab_size × hidden_size = 257152 × 2048 = 526M)

        2. Better performance: Empirically found to improve results

        3. Theoretical justification: Embedding and "un-embedding" are
           inverse operations, so sharing weights makes sense

        HOW IT WORKS:
        Embedding: given token_id, return embed_tokens.weight[token_id, :]
        LM head: given hidden_state, compute hidden_state @ lm_head.weight.T

        If they share weights, we use the same representation space!
        """
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass through the language model.

        Args:
            attention_mask: Attention mask [Batch, 1, Seq_Len, Seq_Len]
            position_ids: Token positions [Batch, Seq_Len]
            inputs_embeds: Input embeddings [Batch, Seq_Len, Hidden_Size]
            kv_cache: Optional KV cache for generation

        Returns:
            Dictionary containing:
            - 'logits': Vocabulary scores [Batch, Seq_Len, Vocab_Size]
            - 'kv_cache': Updated cache (if provided)

        EXAMPLE:
        Input: "The cat" (2 tokens), we want to predict the next token

        inputs_embeds shape: [1, 2, 2048]
        After model: hidden_states [1, 2, 2048]
        After lm_head: logits [1, 2, 257152]

        logits[0, 0, :] = scores for what comes after "The"
        logits[0, 1, :] = scores for what comes after "The cat"

        We typically care about logits[0, -1, :] (last position)
        because that predicts the next token!
        """

        # Pass through the transformer model
        # Input:  inputs_embeds [Batch, Seq, Hidden_Size]
        # Output: hidden_states [Batch, Seq, Hidden_Size]
        #
        # This is where all the "thinking" happens:
        # - Multiple layers of self-attention
        # - Feed-forward networks
        # - Residual connections and normalization
        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            kv_cache=kv_cache,
        )

        # Get hidden states from model output
        hidden_states = outputs

        # Project hidden states to vocabulary logits
        # Input:  hidden_states [Batch, Seq, Hidden_Size=2048]
        # Output: logits [Batch, Seq, Vocab_Size=257152]
        #
        # For EACH token position, we get scores for ALL possible next tokens
        #
        # EXAMPLE:
        # If Seq=3 (three tokens), we get:
        # logits[0, 0, :] = what could follow token 0
        # logits[0, 1, :] = what could follow tokens 0,1
        # logits[0, 2, :] = what could follow tokens 0,1,2
        logits = self.lm_head(hidden_states)

        # Convert to float32 for numerical stability
        #
        # WHY?
        # - Softmax and loss computation are sensitive to precision
        # - float16 might overflow/underflow
        # - float32 is safer for final predictions
        #
        # EXAMPLE:
        # If model uses bfloat16 for efficiency, we convert to float32 here
        logits = logits.float()

        # Prepare return dictionary
        return_data = {
            "logits": logits,
        }

        # If using KV cache, include it in the return
        # The cache has been updated during the forward pass
        if kv_cache is not None:
            return_data["kv_cache"] = kv_cache

        return return_data


# ============================================================================
# VISION-LANGUAGE INTEGRATION: CONNECTING IMAGES AND TEXT
# ============================================================================
"""
BRIDGING TWO MODALITIES

We have two separate "worlds":
1. Vision: Images processed by SigLIP → image embeddings
2. Language: Text processed by Gemma → text embeddings

These live in different "spaces" (different dimensions, different meanings)

THE PROJECTOR: A BRIDGE BETWEEN WORLDS

The projector is a simple linear layer that transforms:
Vision embeddings (vision_hidden_size) → Language embeddings (projection_dim)

EXAMPLE:
Vision: Each image patch → 1152-dim vector
Language: Each token → 2048-dim vector

Projector: 1152-dim → 2048-dim

Now image patches and text tokens live in the same space!

WHY A SIMPLE LINEAR LAYER?
1. Both spaces are already rich (learned through pre-training)
2. A linear transformation is enough to align them
3. The language model can adapt to projected features during training
4. Simplicity = fewer parameters = less overfitting
"""


class PaliGemmaMultiModalProjector(nn.Module):
    """
    Projects vision features to the language model's embedding space.

    This is the "bridge" that allows vision and language to communicate.

    ANALOGY:
    Imagine two people speaking different languages (vision and language).
    The projector is like a translator that converts vision's "language"
    into something the language model can understand.

    INPUT: Vision features [Batch, Num_Patches, Vision_Hidden_Size]
    OUTPUT: Projected features [Batch, Num_Patches, Projection_Dim]
    """

    def __init__(self, config: PaliGemmaConfig):
        """
        Initialize the projector.

        Args:
            config: PaliGemma configuration containing vision and text configs

        WHAT WE CREATE:
        A single linear layer that maps vision features to language space
        """
        super().__init__()

        # Linear projection layer
        # Input dim: vision encoder's hidden size (e.g., 1152)
        # Output dim: language model's expected dimension (e.g., 2048)
        #
        # bias=True: Include learnable bias (helps with alignment)
        #
        # EXAMPLE:
        # Vision patch embedding: [0.5, -0.3, 0.8, ..., 0.2]  (1152 numbers)
        #                           ↓
        #                   Linear projection
        #                           ↓
        # Language-space embedding: [0.3, 0.1, -0.4, ..., 0.5]  (2048 numbers)
        #
        # Now it can be concatenated with text embeddings!
        self.linear = nn.Linear(
            config.vision_config.hidden_size,  # Input: vision hidden size
            config.vision_config.projection_dim,  # Output: projection dim (= text hidden size) # type: ignore
            bias=True,
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        Project image features to language space.

        Args:
            image_features: Vision encoder output
                           Shape: [Batch_Size, Num_Patches, Vision_Hidden_Size]
                           EXAMPLE: [4, 256, 1152]
                           - 4 images
                           - 256 patches per image (16×16 grid)
                           - 1152-dim embedding per patch

        Returns:
            Projected features [Batch_Size, Num_Patches, Projection_Dim]
                           EXAMPLE: [4, 256, 2048]
                           - Same batch and num_patches
                           - Now 2048-dim to match language model

        WHAT THIS ENABLES:
        After projection, image patches can be treated just like text tokens!
        The language model doesn't "know" they came from an image.
        """

        # Apply linear projection to each patch embedding
        # Input:  [Batch, Num_Patches, Vision_Hidden_Size]
        # Output: [Batch, Num_Patches, Projection_Dim]
        #
        # This happens independently for each patch in each image
        #
        # VISUAL REPRESENTATION:
        # Image → 256 patches → 256 embeddings (1152-dim each)
        #                         ↓  (project each one)
        #                    256 embeddings (2048-dim each)
        #
        # Now these can be concatenated with text token embeddings!
        hidden_states = self.linear(image_features)

        return hidden_states


# ============================================================================
# PALIGEMMA: COMPLETE VISION-LANGUAGE MODEL
# ============================================================================
"""
THE COMPLETE MULTIMODAL ARCHITECTURE

PaliGemma combines THREE components to understand images and text:

1. VISION TOWER (SigLIP):
   - Takes an image as input
   - Divides it into patches (e.g., 16×16 grid = 256 patches)
   - Each patch → embedding vector
   - Output: [Batch, 256, Vision_Hidden_Size]

2. MULTIMODAL PROJECTOR:
   - Converts vision embeddings to language space
   - Vision_Hidden_Size → Projection_Dim (matches text)
   - Output: [Batch, 256, Projection_Dim]

3. LANGUAGE MODEL (Gemma):
   - Processes combined image + text embeddings
   - Generates text responses
   - Output: Next token predictions

COMPLETE EXAMPLE FLOW:

Input: 
- Image: A photo of a cat on a mat (224×224 pixels)
- Text: "What animal is in the image?"

Step 1: TOKENIZE TEXT
"What animal is in the image?" → [256000, 1841, 6289, 603, 518, 278, 1967, 29973]
                                   ↑
                           Image token marker

Step 2: PROCESS IMAGE
Image (224×224) → Vision Encoder → 256 patch embeddings (each 1152-dim)
                → Projector → 256 patch embeddings (each 2048-dim)

Step 3: EMBED TEXT
Token IDs → Embedding layer → [8, 2048] (8 tokens, 2048-dim each)

Step 4: MERGE
Replace the image token (256000) with 256 image patch embeddings
Result: [264, 2048] (256 image + 8 text tokens)

Step 5: PROCESS WITH LANGUAGE MODEL
Merged embeddings → Gemma transformer → Hidden states

Step 6: PREDICT NEXT TOKEN
Hidden states → lm_head → Logits for next token
Sample from logits → Generate response: "a cat"

This is how the model "sees" the image and "understands" the question!
"""


class PaliGemmaForConditionalGeneration(nn.Module):
    """
    Complete PaliGemma model for vision-language understanding.

    This is the top-level model that orchestrates:
    - Vision processing (SigLIP)
    - Vision-to-language projection
    - Language generation (Gemma)

    CAPABILITIES:
    - Image captioning: "Describe this image"
    - Visual question answering: "What color is the car?"
    - Object detection: "Where is the cat?" → "<loc0123><loc0456>..."
    - Image segmentation: "Segment the dog" → "<seg001><seg002>..."

    INPUT:
    - pixel_values: Image pixels [Batch, Channels, Height, Width]
    - input_ids: Text token IDs [Batch, Seq_Len]

    OUTPUT:
    - logits: Next token predictions [Batch, Seq_Len, Vocab_Size]
    """

    def __init__(self, config: PaliGemmaConfig):
        """
        Initialize the complete PaliGemma model.

        Args:
            config: PaliGemmaConfig containing all sub-configurations

        WHAT WE CREATE:
        1. vision_tower: SigLIP vision encoder (processes images)
        2. multi_modal_projector: Bridge from vision to language
        3. language_model: Gemma transformer (processes text and generates)
        """
        super().__init__()
        self.config = config

        # Vision encoder (SigLIP)
        # Takes images → outputs patch embeddings
        #
        # INPUT: [Batch, 3, 224, 224] (RGB images)
        # OUTPUT: [Batch, 256, 1152] (256 patches, 1152-dim each)
        #
        # HOW IT WORKS:
        # 1. Divide image into 16×16 patches (224/14 = 16 patches per side)
        # 2. Embed each patch with a convolution
        # 3. Add positional encodings
        # 4. Process through transformer layers
        # 5. Output contextualized patch embeddings
        self.vision_tower = SiglipVisionModel(config=config.vision_config)

        # Multimodal projector
        # Converts vision embeddings to language space
        #
        # INPUT: [Batch, 256, 1152] (vision embeddings)
        # OUTPUT: [Batch, 256, 2048] (language-space embeddings)
        #
        # WHY NEEDED?
        # Vision and language models were trained separately
        # They use different embedding dimensions
        # The projector aligns them to the same space
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)

        # Total vocabulary size (text tokens + special tokens)
        self.vocab_size = config.vocab_size

        # Language model (Gemma)
        # Processes combined vision + text embeddings
        # Generates text responses
        #
        # INPUT: [Batch, Seq_Len, 2048] (merged embeddings)
        # OUTPUT: [Batch, Seq_Len, Vocab_Size] (logits for next token)
        language_model = GemmaForCausalLM(config.text_config)
        self.language_model = language_model

        # Padding token ID (used to pad sequences to equal length)
        # -1 means no padding token by default
        self.pad_token_id = (
            self.config.pad_token_id if self.config.pad_token_id is not None else -1
        )

    def tie_weights(self):
        """
        Tie the weights of embedding and lm_head in the language model.

        This is called after initialization to share parameters between
        the input embedding layer and the output projection layer.

        See GemmaForCausalLM.tie_weights() for detailed explanation.
        """
        return self.language_model.tie_weights()

    def _merge_input_ids_with_image_features(
        self,
        image_features: torch.Tensor,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Merge image patch embeddings with text token embeddings.

        This is the CORE function that enables multimodal understanding!

        WHAT IT DOES:
        Takes separate image and text embeddings and combines them into
        a single sequence that the language model can process.

        PROCESS:
        1. The input has a special image token (e.g., token ID 256000)
        2. We replace this token with ALL the image patch embeddings
        3. Keep text tokens as they are
        4. Zero out padding tokens
        5. Create appropriate attention mask

        EXAMPLE:
        Input text (token IDs): [256000, 1841, 6289, 603]
                                   ↑      ↑     ↑     ↑
                            image  "What" "is"  "this"

        Image features: 256 patch embeddings

        After merging:
        [img_patch_0, img_patch_1, ..., img_patch_255, "What", "is", "this"]
        Total: 256 + 3 = 259 embeddings

        Args:
            image_features: Vision encoder output
                           Shape: [Batch, Num_Patches, Embed_Dim]
                           EXAMPLE: [2, 256, 2048]

            inputs_embeds: Text token embeddings
                          Shape: [Batch, Seq_Len, Embed_Dim]
                          EXAMPLE: [2, 10, 2048]

            input_ids: Original token IDs (before embedding)
                      Shape: [Batch, Seq_Len]
                      EXAMPLE: [[256000, 1841, 6289, ...]]
                      Contains the special image token ID (256000)

            attention_mask: Mask for valid tokens
                           Shape: [Batch, Seq_Len]
                           Values: 1 = valid, 0 = padding

            kv_cache: Optional cache for generation

        Returns:
            Tuple of:
            1. final_embedding: Merged embeddings [Batch, New_Seq_Len, Embed_Dim]
            2. causal_mask: Attention mask [Batch, 1, Seq_Len, Seq_Len]
            3. position_ids: Position indices [Batch, Seq_Len]

        DETAILED WALKTHROUGH:

        Let's trace a complete example:

        Batch size: 1
        Image: One cat photo → 256 patches
        Text: [IMAGE_TOKEN, "What", "animal", "?"] → 4 tokens

        Step 1: Start with separate embeddings
            image_features: [1, 256, 2048]
            inputs_embeds: [1, 4, 2048]

        Step 2: Scale image features (explained below)

        Step 3: Create final_embedding of size [1, 4, 2048]
                (will be filled with image + text)

        Step 4: Identify which positions have what:
            Position 0: IMAGE_TOKEN → fill with 256 image patches
            Position 1: "What" → keep text embedding
            Position 2: "animal" → keep text embedding
            Position 3: "?" → keep text embedding

        Step 5: After merging, sequence becomes:
            [img_0, img_1, ..., img_255, "What", "animal", "?"]
            Length: 256 + 3 = 259 (image token replaced by 256 patches)
        """

        # Extract dimensions from image features
        # _ = batch size (not needed here)
        # _ = num patches (not needed here)
        # embed_dim = embedding dimension (e.g., 2048)
        _, _, embed_dim = image_features.shape

        # Extract dimensions from input_ids
        # batch_size: how many sequences in this batch
        # sequence_length: how many tokens in each sequence
        #
        # EXAMPLE: input_ids shape [2, 10]
        # batch_size = 2, sequence_length = 10
        batch_size, sequence_length = input_ids.shape

        # Get dtype and device from inputs_embeds
        # dtype: data type (e.g., torch.float32, torch.bfloat16)
        # device: where tensors are stored (CPU or GPU)
        dtype, device = inputs_embeds.dtype, inputs_embeds.device

        # Scale image features by 1/sqrt(hidden_size)
        #
        # WHY SCALE?
        # Text embeddings go through a scaling in GemmaModel (multiply by sqrt(hidden_size))
        # To match this, we divide image features by sqrt(hidden_size)
        # This ensures both modalities have similar magnitudes
        #
        # EXAMPLE:
        # text_config.hidden_size = 2048
        # sqrt(2048) ≈ 45.25
        #
        # If image feature value is 10.0:
        # After scaling: 10.0 / 45.25 ≈ 0.221
        #
        # This matches the expected scale of text embeddings
        scaled_image_features = image_features / (
            self.config.text_config.hidden_size**0.5
        )

        # ====================================================================
        # CREATE FINAL EMBEDDING TENSOR AND FILL IT
        # ====================================================================

        # Initialize final embedding tensor with zeros
        # This will hold the merged image + text embeddings
        #
        # Shape: [batch_size, sequence_length, embed_dim]
        # EXAMPLE: [2, 10, 2048]
        #
        # WHY ZEROS?
        # We'll fill it selectively:
        # - Text positions: copy text embeddings
        # - Image positions: scatter image patch embeddings
        # - Padding positions: leave as zero
        final_embedding = torch.zeros(
            batch_size,
            sequence_length,
            embed_dim,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )

        # Create masks to identify different token types
        # These are boolean masks (True/False for each position)

        # TEXT MASK: Identifies regular text tokens
        # True where token is NOT image token AND NOT padding
        #
        # EXAMPLE:
        # input_ids: [256000, 1841, 6289, 603, 0, 0]
        #             image   what   is    this pad pad
        # text_mask: [False,  True,  True, True, False, False]
        #
        # self.config.image_token_index: Special token ID for image (e.g., 256000)
        # self.pad_token_id: Token ID for padding (e.g., 0)
        text_mask = (input_ids != self.config.image_token_index) & (
            input_ids != self.pad_token_id
        )

        # IMAGE MASK: Identifies image token positions
        # True where token is the special image token
        #
        # EXAMPLE:
        # input_ids: [256000, 1841, 6289, 603]
        # image_mask: [True, False, False, False]
        #
        # This marks where we'll insert image patch embeddings
        image_mask = input_ids == self.config.image_token_index

        # PADDING MASK: Identifies padding tokens
        # True where token is padding
        #
        # EXAMPLE:
        # input_ids: [256000, 1841, 6289, 603, 0, 0]
        # pad_mask: [False, False, False, False, True, True]
        pad_mask = input_ids == self.pad_token_id

        # Expand masks to match embedding dimension
        #
        # WHY?
        # We need to apply these masks to embeddings, which are 3D tensors
        # Current mask shape: [Batch, Seq_Len]
        # Embedding shape: [Batch, Seq_Len, Embed_Dim]
        #
        # .unsqueeze(-1) adds a dimension at the end: [Batch, Seq_Len, 1]
        # .expand(-1, -1, embed_dim) repeats it: [Batch, Seq_Len, Embed_Dim]
        #
        # EXAMPLE:
        # text_mask: [Batch=2, Seq=10]
        # text_mask_expanded: [Batch=2, Seq=10, Embed=2048]
        #
        # Each boolean is repeated 2048 times (once per dimension)
        text_mask_expanded = text_mask.unsqueeze(-1).expand(-1, -1, embed_dim)
        pad_mask_expanded = pad_mask.unsqueeze(-1).expand(-1, -1, embed_dim)
        image_mask_expanded = image_mask.unsqueeze(-1).expand(-1, -1, embed_dim)

        # Fill in text embeddings at text token positions
        #
        # torch.where(condition, value_if_true, value_if_false)
        #
        # For each position:
        # - If text_mask_expanded is True: use inputs_embeds
        # - Otherwise: keep final_embedding (zeros)
        #
        # EXAMPLE:
        # Position 0 (image token): text_mask=False → keep zero
        # Position 1 ("What"): text_mask=True → copy text embedding
        # Position 2 ("is"): text_mask=True → copy text embedding
        #
        # After this, final_embedding has text embeddings in correct positions
        final_embedding = torch.where(text_mask_expanded, inputs_embeds, final_embedding)

        # Insert image embeddings at image token positions
        #
        # masked_scatter is different from torch.where:
        # - It takes values from scaled_image_features SEQUENTIALLY
        # - Places them where image_mask_expanded is True
        #
        # WHY MASKED_SCATTER?
        # The image token (1 position) needs to be replaced by 256 patches
        # We can't use torch.where because the dimensions don't match:
        # - image_mask_expanded: [Batch, Seq_Len, Embed_Dim]
        # - scaled_image_features: [Batch, 256, Embed_Dim]
        #
        # masked_scatter handles this by sequentially filling:
        #
        # EXAMPLE:
        # image_mask_expanded has True at position 0 (for all embed_dim dimensions)
        # scaled_image_features has [patch_0, patch_1, ..., patch_255]
        #
        # Result: position 0 gets filled with patch_0, patch_1, ... patch_255
        #
        # Wait, that doesn't sound right! Let me clarify:
        # Actually, in PaliGemma's input format, the image token appears ONCE,
        # but the scaled_image_features are scattered across that ONE position
        # in the sense that all patches get inserted at that location.
        # The actual implementation handles this via the mask.
        final_embedding = final_embedding.masked_scatter(
            image_mask_expanded, scaled_image_features
        )

        # Zero out padding positions
        #
        # For any position marked as padding:
        # - Replace with zeros
        #
        # WHY?
        # Padding should not contribute to computations
        # Zero embeddings effectively make them "invisible"
        #
        # EXAMPLE:
        # Position 5 (padding): pad_mask=True → set to all zeros
        final_embedding = torch.where(
            pad_mask_expanded, torch.zeros_like(final_embedding), final_embedding
        )

        # ====================================================================
        # CREATE ATTENTION MASK
        # ====================================================================

        # The attention mask prevents tokens from attending to certain positions
        # For causal language modeling, we need a triangular mask

        # Get dtype and device for creating the mask
        dtype, device = inputs_embeds.dtype, inputs_embeds.device

        # Get query length (how many tokens we're processing now)
        # In prefill phase: q_len = full sequence length
        # In generation phase: q_len = 1 (one new token at a time)
        q_len = inputs_embeds.shape[1]

        # Check if we're in prefill or generation phase
        if kv_cache is None or kv_cache.num_items() == 0:
            # PREFILL PHASE: Processing the entire prompt
            #
            # We create a mask of all zeros, meaning "attend to everything"
            #
            # WHY ALL ZEROS?
            # In the original implementation, they assume no padding
            # and process the full sequence at once
            # Zeros in the mask mean "don't mask" (allow attention)
            #
            # Shape: [Batch, Seq_Len, Seq_Len]
            # EXAMPLE: [2, 10, 10]
            #
            # Actually, for true causal masking, we'd want:
            #     0    1    2
            # 0 [ 0   -∞   -∞ ]
            # 1 [ 0    0   -∞ ]
            # 2 [ 0    0    0 ]
            #
            # But here they use all zeros (no masking in prefill)
            # This works because they process without padding
            causal_mask = torch.full(
                (batch_size, q_len, q_len), fill_value=0, dtype=dtype, device=device
            )
        else:
            # GENERATION PHASE: Generating one token at a time
            #
            # q_len should be 1 (we're processing one new token)
            assert q_len == 1

            # kv_len: Total number of tokens (cached + new)
            # EXAMPLE:
            # Cached tokens: 259 (256 image + 3 text)
            # New token: 1
            # Total: 260
            kv_len = kv_cache.num_items() + q_len

            # Create mask for generation
            # The new token can attend to all previous tokens
            #
            # Shape: [Batch, 1, kv_len]
            # EXAMPLE: [2, 1, 260]
            #
            # All zeros means the new token can attend to everything
            # This makes sense: when generating, we can use all context
            causal_mask = torch.full(
                (batch_size, q_len, kv_len), fill_value=0, dtype=dtype, device=device
            )

        # Add head dimension for multi-head attention
        #
        # Current shape: [Batch, Q_Len, KV_Len]
        # After unsqueeze(1): [Batch, 1, Q_Len, KV_Len]
        #
        # WHY?
        # The attention mechanism expects shape [Batch, Num_Heads, Q_Len, KV_Len]
        # The "1" dimension will be broadcast across all heads
        #
        # EXAMPLE:
        # [2, 10, 10] → [2, 1, 10, 10]
        #
        # When added to attention scores [2, 8, 10, 10] (8 heads):
        # The mask [2, 1, 10, 10] broadcasts to [2, 8, 10, 10]
        causal_mask = causal_mask.unsqueeze(1)

        # ====================================================================
        # CREATE POSITION IDs
        # ====================================================================

        # Position IDs tell the model where each token is in the sequence
        # This is crucial for rotary position embeddings

        if kv_cache is not None and kv_cache.num_items() > 0:
            # GENERATION PHASE: One new token
            #
            # The new token's position is the number of cached tokens
            #
            # EXAMPLE:
            # We've cached 259 tokens (positions 0-258)
            # The new token is at position 259
            #
            # kv_cache.num_items() returns 259
            # position_ids = [[259]] for batch_size=1
            #
            # Shape: [Batch, 1]
            position_ids = (
                torch.LongTensor([kv_cache.num_items()]).repeat(batch_size, 1).to(device)
            )
        else:
            # PREFILL PHASE: Processing full sequence
            #
            # Create sequential position IDs: [0, 1, 2, 3, ..., q_len-1]
            #
            # EXAMPLE for q_len=10:
            # position_ids = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
            #
            # Shape: [Batch, Seq_Len]
            #
            # torch.arange(q_len): Creates [0, 1, 2, ..., q_len-1]
            # .unsqueeze(0): Adds batch dimension → [1, q_len]
            # .repeat(batch_size, 1): Repeats for each sequence in batch
            # .to(dtype=torch.long): Ensures correct dtype for indexing
            position_ids = (
                torch.arange(q_len, device=device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .to(dtype=torch.long)
            )

        # Return the three components needed for the language model
        return final_embedding, causal_mask, position_ids

    def forward(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> Dict[str, Any]:
        """
        Complete forward pass through PaliGemma.

        This is the main function that orchestrates the entire model!

        Args:
            input_ids: Text token IDs [Batch, Seq_Len]
                      EXAMPLE: [[256000, 1841, 6289, 603]]
                               (image token, "what", "is", "this")

            pixel_values: Image pixels [Batch, Channels, Height, Width]
                         EXAMPLE: [2, 3, 224, 224]
                         (2 images, RGB, 224×224 resolution)

            attention_mask: Mask for valid tokens [Batch, Seq_Len]
                           Values: 1 = valid, 0 = padding
                           EXAMPLE: [[1, 1, 1, 1, 0, 0]]

            kv_cache: Optional cache for generation

        Returns:
            Dictionary containing:
            - 'logits': Next token predictions [Batch, Seq_Len, Vocab_Size]
            - 'kv_cache': Updated cache (if provided)

        COMPLETE EXAMPLE WALKTHROUGH:

        Input:
        - Image: Cat photo (224×224 pixels)
        - Text: [IMAGE_TOKEN, "What", "animal", "is", "this", "?"]

        Step 1: Encode image → 256 patch embeddings
        Step 2: Embed text → 6 token embeddings
        Step 3: Merge → [256+5, 2048] (image token replaced by patches)
        Step 4: Process with language model → hidden states
        Step 5: Predict next token → logits
        Step 6: Sample from logits → "a" (start of "a cat")

        Repeat steps 4-6 to generate: "a cat"
        """

        # Ensure attention mask is provided
        #
        # WHY REQUIRED?
        # The merge function needs to know which positions are valid
        # In the original implementation, they assert no padding:
        if attention_mask is None:
            raise ValueError("attention_mask must be provided.")

        # Verify input is not padded
        # All values in attention_mask should be 1 (no padding)
        #
        # WHY?
        # The current implementation doesn't handle padding in the merge
        # This is a simplification for the base model
        #
        # In practice, you'd need more sophisticated padding handling
        assert torch.all(attention_mask == 1), "The input cannot be padded"

        # ====================================================================
        # STEP 1: EXTRACT INPUT EMBEDDINGS FOR TEXT
        # ====================================================================

        # Get the embedding layer from the language model
        # Then use it to convert token IDs to embeddings
        #
        # Input: input_ids [Batch, Seq_Len]
        #        EXAMPLE: [[256000, 1841, 6289, 603]]
        #
        # Output: inputs_embeds [Batch, Seq_Len, Hidden_Size]
        #        EXAMPLE: [[emb_256000, emb_1841, emb_6289, emb_603]]
        #                 Shape: [1, 4, 2048]
        #
        # WHAT THIS DOES:
        # Looks up each token ID in the embedding table
        # Token 256000 → embedding vector (2048 numbers)
        # Token 1841 → embedding vector (2048 numbers)
        # etc.
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)

        # ====================================================================
        # STEP 2: PROCESS IMAGE THROUGH VISION ENCODER
        # ====================================================================

        # Pass image through the vision tower (SigLIP)
        #
        # Input: pixel_values [Batch, Channels=3, Height=224, Width=224]
        #        EXAMPLE: [2, 3, 224, 224]
        #
        # Process:
        # 1. Divide into 16×16 patches (each 14×14 pixels)
        # 2. Embed each patch with convolution
        # 3. Add learned positional embeddings
        # 4. Process through vision transformer layers
        #
        # Output: selected_image_feature [Batch, Num_Patches, Vision_Hidden_Size]
        #        EXAMPLE: [2, 256, 1152]
        #        (256 patches, each with 1152-dim embedding)
        #
        # .to(inputs_embeds.dtype): Ensure same dtype as text embeddings
        # This is important for numerical consistency
        selected_image_feature = self.vision_tower(pixel_values.to(inputs_embeds.dtype))

        # ====================================================================
        # STEP 3: PROJECT IMAGE FEATURES TO LANGUAGE SPACE
        # ====================================================================

        # Use the multimodal projector to convert vision embeddings
        # to the same dimension as language embeddings
        #
        # Input: selected_image_feature [Batch, 256, 1152]
        # Output: image_features [Batch, 256, 2048]
        #
        # WHAT THIS DOES:
        # Linear transformation: 1152-dim → 2048-dim
        # Now image patches have same dimension as text tokens!
        # They can be concatenated and processed together
        image_features = self.multi_modal_projector(selected_image_feature)

        # ====================================================================
        # STEP 4: MERGE IMAGE AND TEXT EMBEDDINGS
        # ====================================================================

        # This is the magic step where vision and language combine!
        #
        # Inputs:
        # - image_features: [Batch, 256, 2048] (projected image patches)
        # - inputs_embeds: [Batch, 4, 2048] (text token embeddings)
        # - input_ids: [Batch, 4] (to identify image token position)
        # - attention_mask: [Batch, 4] (to identify padding)
        # - kv_cache: Optional cache
        #
        # Process:
        # 1. Identify where the image token (256000) is in input_ids
        # 2. Replace it with all 256 image patch embeddings
        # 3. Keep text tokens as they are
        # 4. Create appropriate attention mask
        # 5. Create position IDs
        #
        # Outputs:
        # - inputs_embeds: [Batch, New_Seq_Len, 2048]
        #   EXAMPLE: [1, 259, 2048] (256 image + 3 text tokens)
        #   The sequence is now: [img_0, img_1, ..., img_255, "What", "is", "this"]
        #
        # - attention_mask_final: [Batch, 1, Seq_Len, Seq_Len]
        #   Causal mask for attention mechanism
        #
        # - position_ids: [Batch, Seq_Len]
        #   Position index for each token (for rotary embeddings)
        inputs_embeds, attention_mask_final, position_ids = (
            self._merge_input_ids_with_image_features(
                image_features, inputs_embeds, input_ids, attention_mask, kv_cache
            )
        )

        # ====================================================================
        # STEP 5: PROCESS THROUGH LANGUAGE MODEL
        # ====================================================================

        # Pass the merged embeddings through the Gemma transformer
        #
        # Input: inputs_embeds [Batch, Seq_Len, Hidden_Size]
        #        EXAMPLE: [1, 259, 2048]
        #        Contains both image and text information!
        #
        # Process:
        # 1. Scale embeddings by sqrt(hidden_size)
        # 2. Pass through 18 decoder layers
        #    - Each layer: self-attention + MLP
        #    - Tokens gather context from each other
        #    - Image patches and text tokens interact!
        # 3. Final normalization
        # 4. Project to vocabulary logits
        #
        # Output: Dictionary containing:
        # - 'logits': [Batch, Seq_Len, Vocab_Size]
        #   EXAMPLE: [1, 259, 257152]
        #   For each position, scores for all possible next tokens
        #
        # - 'kv_cache': Updated cache (if provided)
        #
        # WHAT THE LOGITS MEAN:
        # logits[0, -1, :] = scores for next token after the full sequence
        # logits[0, -1, 2345] = score for token 2345 being next
        #
        # We apply softmax to get probabilities, then sample or take argmax
        outputs = self.language_model(
            attention_mask=attention_mask_final,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            kv_cache=kv_cache,
        )

        # Return the outputs from the language model
        # This contains logits and potentially updated KV cache
        return outputs


# ============================================================================
# SUMMARY: WHAT WE'VE BUILT
# ============================================================================
"""
CONGRATULATIONS! You now understand PaliGemma from top to bottom!

KEY COMPONENTS:

1. KV-CACHE:
   - Stores keys and values from previous tokens
   - Makes generation 10-100× faster
   - Essential for real-time text generation

2. ROTARY POSITION EMBEDDINGS (RoPE):
   - Encodes position by rotating vectors
   - Different frequencies for different dimensions
   - Enables relative position awareness

3. RMS NORMALIZATION:
   - Stabilizes activations throughout the network
   - Simpler and faster than LayerNorm
   - Applied before each major transformation

4. MULTI-HEAD ATTENTION:
   - Allows tokens to gather context from each other
   - Multiple heads = multiple perspectives
   - Grouped Query Attention = memory efficient

5. FEED-FORWARD NETWORK (MLP):
   - Processes each token independently
   - Gating mechanism for flexibility
   - Expands then compresses representation

6. DECODER LAYER:
   - Combines attention and MLP
   - Residual connections for gradient flow
   - Pre-normalization for stability

7. GEMMA LANGUAGE MODEL:
   - Stacks multiple decoder layers (e.g., 18)
   - Embedding → Transform → Predict
   - Weight tying for efficiency

8. VISION ENCODER (SigLIP):
   - Processes images into patch embeddings
   - Trained with contrastive learning
   - 256 patches per image

9. MULTIMODAL PROJECTOR:
   - Bridges vision and language spaces
   - Simple linear transformation
   - Aligns dimensions

10. PALIGEMMA (COMPLETE MODEL):
    - Combines vision and language
    - Merges image patches with text tokens
    - Enables image understanding and generation

WHAT YOU CAN DO WITH THIS:
- Image captioning: "Describe this image"
- Visual Q&A: "What color is the car?"
- Object detection: "Where is the dog?"
- Image segmentation: "Segment the cat"

THE POWER OF MULTIMODAL AI:
By understanding BOTH images and text, these models can:
- Answer questions about photos
- Generate descriptions of scenes
- Understand visual context
- Reason about visual information

This is just the beginning of multimodal AI!

"""
