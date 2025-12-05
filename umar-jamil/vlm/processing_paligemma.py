"""
================================================================================
PALIGEMMA IMAGE AND TEXT PROCESSING
================================================================================

This module handles the preprocessing pipeline for PaliGemma's multimodal inputs:
1. IMAGE PROCESSING: Convert PIL images → normalized tensors for vision encoder
2. TEXT PROCESSING: Tokenize text prompts with special image tokens

REAL-WORLD ANALOGY:
Think of this as preparing ingredients before cooking:
- Images: Wash, peel, chop vegetables (resize, normalize, format)
- Text: Measure and arrange ingredients (tokenize, add special markers)

The vision model and language model have specific "tastes" (requirements),
so we need to prepare inputs exactly as they expect.

Key Components:
1. Image normalization (standardize pixel values)
2. Image resizing (consistent dimensions)
3. Text tokenization (convert words to numbers)
4. Special token handling (marking where images go)

Author: Based on PaliGemma paper and HuggingFace implementation
================================================================================
"""

from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from PIL.Image import Resampling

# ============================================================================
# NORMALIZATION CONSTANTS
# ============================================================================
"""
WHY NORMALIZE IMAGES?

Neural networks work best when inputs are in a consistent range.
Without normalization:
- Some pixels: 0 (black)
- Some pixels: 255 (white)
- Range: [0, 255] - very large!

After normalization:
- Mean: 0 (centered)
- Std: 1 (unit variance)
- Range: approximately [-1, 1] - much smaller!

IMAGENET STANDARD:
These values are industry standard for vision transformers.
They were found to work well empirically.

Formula: normalized_pixel = (pixel / 255.0 - 0.5) / 0.5
        = (pixel / 255.0 - 0.5) / 0.5
        = 2 * (pixel / 255.0) - 1

EXAMPLE:
- Black pixel (0): (0/255 - 0.5)/0.5 = -1.0
- Gray pixel (128): (128/255 - 0.5)/0.5 ≈ 0.004 (almost 0)
- White pixel (255): (255/255 - 0.5)/0.5 = 1.0

Range is now [-1, 1] instead of [0, 255]!
"""

# Mean values for RGB channels (used for normalization)
# Each channel (R, G, B) is normalized independently with mean 0.5
IMAGENET_STANDARD_MEAN = [0.5, 0.5, 0.5]

# Standard deviation values for RGB channels
# Each channel is normalized with std 0.5
IMAGENET_STANDARD_STD = [0.5, 0.5, 0.5]


# ============================================================================
# TEXT FORMATTING: ADDING IMAGE TOKENS
# ============================================================================


def add_image_tokens_to_prompt(
    prefix_prompt: str, bos_token: str, image_seq_len: int, image_token: str
) -> str:
    """
    Format text prompt according to PaliGemma's training format.

    PaliGemma was trained with a very specific input format:
    [<image>] × 256 + <bos> + user_prompt + \n

    We MUST match this format exactly for the model to work correctly!

    REAL-WORLD ANALOGY:
    Like filling out a form with specific fields in a specific order.
    If you put your name where the address goes, the form won't work!

    Args:
        prefix_prompt: User's text query
                      EXAMPLE: "What is in this image?"

        bos_token: Beginning of sequence token (usually "<bos>")
                  Marks where the actual text starts

        image_seq_len: Number of image patch tokens
                      EXAMPLE: 256 for 16×16 grid of patches
                      This comes from: (image_size / patch_size)²
                      For 224×224 image with 14×14 patches: (224/14)² = 16² = 256

        image_token: Special token representing image (usually "<image>")
                    This is a placeholder that will be replaced with actual
                    image patch embeddings later

    Returns:
        Formatted prompt string ready for tokenization

    COMPLETE EXAMPLE:

    Input:
        prefix_prompt = "describe this"
        bos_token = "<bos>"
        image_seq_len = 256
        image_token = "<image>"

    Output:
        "<image><image><image>...<image><bos>describe this\n"
        └─────── 256 times ──────┘

    WHY THIS FORMAT?

    1. IMAGE TOKENS FIRST (<image> × 256):
       - Reserves space for image patch embeddings
       - During processing, these tokens get replaced with actual image features
       - 256 tokens = 16×16 grid of image patches

    2. BOS TOKEN (<bos>):
       - Marks the beginning of the text sequence
       - Helps the model distinguish image from text

    3. USER PROMPT ("describe this"):
       - The actual question or instruction

    4. NEWLINE (\n):
       - CRITICAL! Model was trained with this
       - Without it, model performance degrades
       - Signals "end of input, start generating response"

    VISUAL REPRESENTATION:

    ┌─────────────────────────────────────────────────┐
    │ <image><image>...<image> │ <bos> │ prompt │ \n │
    │    (256 image tokens)    │(start)│ (text) │(go)│
    └─────────────────────────────────────────────────┘

    After embedding merge, this becomes:
    ┌─────────────────────────────────────────────────┐
    │ [img_patch_0, img_patch_1, ... img_patch_255,  │
    │  emb_bos, emb_what, emb_is, emb_this, emb_\n]  │
    └─────────────────────────────────────────────────┘

    IMPORTANT NOTES:

    From the PaliGemma blog:
    "The input text is tokenized normally. A <bos> token is added at the
    beginning, and an additional newline token (\n) is appended. This
    newline token is an essential part of the input prompt the model was
    trained with, so adding it explicitly ensures it's always there."

    The model was trained to:
    - Receive image tokens first
    - Then see <bos>
    - Then read the prompt
    - Then see \n (which triggers generation)

    Changing this format will break the model!
    """

    # Construct the formatted prompt
    #
    # f"{image_token * image_seq_len}":
    #   Repeats the image token string image_seq_len times
    #   EXAMPLE: "<image>" * 3 = "<image><image><image>"
    #   For image_seq_len=256, we get 256 consecutive "<image>" tokens
    #
    # f"{bos_token}":
    #   Beginning of sequence marker
    #   EXAMPLE: "<bos>"
    #
    # f"{prefix_prompt}":
    #   The user's actual text
    #   EXAMPLE: "What color is the sky?"
    #
    # "\n":
    #   Mandatory newline at the end
    #   This was part of training data, so it's REQUIRED
    #   Think of it as "press ENTER to submit"
    return f"{image_token * image_seq_len}{bos_token}{prefix_prompt}\n"


# ============================================================================
# IMAGE PREPROCESSING: RESCALING
# ============================================================================


def rescale(image: np.ndarray, scale: float, dtype: np.dtype[np.float32]) -> np.ndarray:
    """
    Rescale pixel values from [0, 255] integer range to [0, 1] float range.

    WHY RESCALE?

    Raw images from cameras/files:
    - Values: 0 to 255 (uint8)
    - Range: 256 possible values per channel
    - Type: Integer

    Neural networks prefer:
    - Values: 0.0 to 1.0 (float32)
    - Range: Continuous values
    - Type: Floating point (allows gradients)

    ANALOGY:
    Like converting temperature from Fahrenheit to Celsius.
    Same information, different scale that's easier to work with.

    Args:
        image: Input image array
              Shape: [Height, Width, Channels]
              EXAMPLE: [224, 224, 3] for RGB image
              Dtype: uint8 (values 0-255)

        scale: Scaling factor to apply
              Typically: 1/255.0 ≈ 0.00392156862745
              This converts [0, 255] → [0, 1]

        dtype: Target data type
              np.dtype[np.float32] for 32-bit floating point
              WHY float32? Good balance of precision and memory

    Returns:
        Rescaled image array
        Shape: [Height, Width, Channels] (same as input)
        Dtype: float32
        Values: [0.0, 1.0] range

    EXAMPLE TRANSFORMATION:

    Input pixel values (uint8):
    [
      [  0,  64, 128],  ← Black, dark gray, medium gray
      [192, 255, 128],  ← Light gray, white, medium gray
    ]

    After rescaling (float32):
    [
      [0.000, 0.251, 0.502],  ← 0/255, 64/255, 128/255
      [0.753, 1.000, 0.502],  ← 192/255, 255/255, 128/255
    ]

    MATH:
    For each pixel value p:
        new_value = p × scale
        new_value = p × (1/255)
        new_value = p / 255

    EXAMPLE:
    - Pixel value 0: 0 × (1/255) = 0.0 (black stays black)
    - Pixel value 128: 128 × (1/255) = 0.502 (middle gray)
    - Pixel value 255: 255 × (1/255) = 1.0 (white stays white)

    WHY THIS STEP IS IMPORTANT:
    1. Neural networks use floating-point arithmetic
    2. Smaller values (0-1 vs 0-255) prevent numerical overflow
    3. Standardizes input range across different image sources
    4. Prepares for next step (normalization)
    """

    # Multiply every pixel by the scale factor
    # Broadcasting applies this to all pixels simultaneously
    #
    # If image is [224, 224, 3] and scale is 0.00392:
    # Every one of the 224×224×3 = 150,528 pixels gets multiplied
    #
    # EXAMPLE:
    # image[0, 0, 0] = 100 (uint8) → 100 × 0.00392 = 0.392 (float)
    # image[0, 0, 1] = 200 (uint8) → 200 × 0.00392 = 0.784 (float)
    rescaled_image = image * scale

    # Convert to target dtype (float32)
    #
    # WHY?
    # After multiplication, the array might still be float64 or mixed type
    # We explicitly cast to float32 for:
    # 1. Memory efficiency (float32 uses half the memory of float64)
    # 2. Compatibility with GPU operations (GPUs prefer float32)
    # 3. Consistency (all images have same dtype)
    #
    # MEMORY EXAMPLE:
    # [224, 224, 3] image:
    # - uint8: 150,528 bytes ≈ 150 KB
    # - float32: 602,112 bytes ≈ 602 KB (4× larger)
    # - float64: 1,204,224 bytes ≈ 1.2 MB (8× larger)
    #
    # float32 is the sweet spot: precise enough, not too large
    rescaled_image = rescaled_image.astype(dtype)

    return rescaled_image


# ============================================================================
# IMAGE PREPROCESSING: RESIZING
# ============================================================================


def resize(
    image: Image.Image,
    size: Tuple[int, int],
    resample: Optional[Resampling] = None,
    reducing_gap: Optional[int] = None,
) -> Image.Image:
    """
    Resize a PIL Image to a target size using high-quality resampling.

    WHY RESIZE?

    Neural networks require fixed-size inputs:
    - Model expects: 224×224 pixels
    - User uploads: 4000×3000 photo, 640×480 webcam, 1920×1080 screenshot
    - Solution: Resize everything to 224×224

    ANALOGY:
    Like fitting different sized photos into a standard picture frame.
    You might need to crop, stretch, or shrink them to fit.

    Args:
        image: Input PIL Image
              Can be any size, e.g., (4000, 3000) or (640, 480)
              Mode: Usually 'RGB' (3 channels)

        size: Target dimensions as (width, height)
             EXAMPLE: (224, 224)
             Note: PIL uses (width, height), numpy uses (height, width)!

        resample: Resampling algorithm
                 Options:
                 - Resampling.NEAREST: Fast, blocky (like Minecraft)
                 - Resampling.BILINEAR: Medium quality, medium speed
                 - Resampling.BICUBIC: High quality, slower (RECOMMENDED)
                 - Resampling.LANCZOS: Highest quality, slowest

                 BICUBIC is standard for vision transformers

        reducing_gap: Optimization for downsampling large images
                     If set to N, first downsamples by factor of N,
                     then applies final resize. Faster for large images.

    Returns:
        Resized PIL Image
        Size: Exactly (width, height) as specified
        Mode: Same as input (e.g., 'RGB')
        Dtype: Still uint8 [0-255]

    VISUAL EXAMPLE:

    Input image (4000×3000):
    ┌─────────────────────────────────┐
    │                                 │
    │                                 │
    │          Big Photo              │
    │                                 │
    │                                 │
    └─────────────────────────────────┘

    After resize (224×224):
    ┌──────┐
    │ Tiny │
    │Photo │
    └──────┘

    RESAMPLING QUALITY COMPARISON:

    Original: Clear, detailed

    NEAREST (fast, low quality):
    ┌──┬──┬──┐
    │██│░░│██│  Blocky, pixelated
    ├──┼──┼──┤  Each output pixel = nearest input pixel
    │░░│██│░░│  Fast but ugly
    └──┴──┴──┘

    BICUBIC (recommended):
    ┌──────┐
    │▓▒░▒▓│  Smooth gradients
    │▒░░░▒│  Each output pixel = weighted average of 16 input pixels
    │▓▒░▒▓│  Good balance of quality and speed
    └──────┘

    ASPECT RATIO WARNING:

    Input: 800×600 (4:3 ratio)
    Output: 224×224 (1:1 ratio)
    Result: Image will be STRETCHED!

    ┌─────┐      ┌──┐
    │ 🙂 │  →  │😐│  (face becomes squished)
    └─────┘      └──┘

    PaliGemma handles this by center-cropping during training,
    but inference just stretches. The model learned to handle this.

    PERFORMANCE NOTES:

    Resizing 4000×3000 → 224×224:
    - NEAREST: ~2ms (very fast)
    - BILINEAR: ~5ms (fast)
    - BICUBIC: ~10ms (medium)
    - LANCZOS: ~15ms (slow)

    For real-time applications, BICUBIC is the sweet spot.
    """

    # Extract target width and height
    # Remember: PIL uses (width, height), not (height, width)!
    #
    # EXAMPLE:
    # size = (224, 224)
    # width = 224, height = 224
    width, height = size

    # Call PIL's resize method
    #
    # WHAT HAPPENS UNDER THE HOOD:
    # 1. Creates new image of size (width, height)
    # 2. For each pixel in new image:
    #    a. Maps to corresponding location in old image
    #    b. Uses resampling algorithm to compute new value
    #    c. Writes to new image
    # 3. Returns new image
    #
    # BICUBIC ALGORITHM:
    # For each output pixel:
    #   1. Find corresponding position in input image (may be fractional)
    #   2. Take 4×4 grid of pixels around that position
    #   3. Fit a cubic polynomial through them
    #   4. Evaluate polynomial at the exact position
    #   5. Use that as the new pixel value
    #
    # This creates smooth, high-quality results
    resized_image = image.resize(
        (width, height),  # Target size
        resample=resample,  # Resampling method
        reducing_gap=reducing_gap,  # Optimization parameter
    )

    return resized_image


# ============================================================================
# IMAGE PREPROCESSING: NORMALIZATION
# ============================================================================


def normalize(
    image: np.ndarray,
    mean: Union[float, Iterable[float]],
    std: Union[float, Iterable[float]],
) -> np.ndarray:
    """
    Normalize image to have zero mean and unit variance per channel.

    This is the FINAL and MOST IMPORTANT preprocessing step!

    WHY NORMALIZE?

    After rescaling, pixel values are in [0, 1]:
    - Mean: around 0.5 (mid-gray)
    - Variance: varies by image (some bright, some dark)

    Neural networks train better when inputs are:
    - Mean: 0 (centered at origin)
    - Std: 1 (unit variance)

    ANALOGY:
    Like standardizing test scores:
    - Raw scores: 60, 75, 90 (hard to compare across different tests)
    - Z-scores: -1, 0, +1 (now comparable, centered at 0)

    MATHEMATICAL FORMULA:

    For each pixel value p:
        normalized_p = (p - mean) / std

    WHY THIS FORMULA?
    - Subtracting mean: Centers data at 0
    - Dividing by std: Scales variance to 1

    Args:
        image: Input image array (after rescaling)
              Shape: [Height, Width, Channels]
              EXAMPLE: [224, 224, 3]
              Dtype: float32
              Values: [0.0, 1.0] range (from rescale step)

        mean: Mean value(s) to subtract
             Can be:
             - Single float: 0.5 (same for all channels)
             - List: [0.5, 0.5, 0.5] (one per RGB channel)

             STANDARD: [0.5, 0.5, 0.5] for ImageNet

        std: Standard deviation value(s) to divide by
            Can be:
            - Single float: 0.5
            - List: [0.5, 0.5, 0.5]

            STANDARD: [0.5, 0.5, 0.5] for ImageNet

    Returns:
        Normalized image array
        Shape: [Height, Width, Channels] (unchanged)
        Dtype: float32
        Values: Approximately [-1, 1] range
        Mean: ~0 per channel
        Std: ~1 per channel

    COMPLETE TRANSFORMATION EXAMPLE:

    Start (after rescale):
    Red channel pixels: [0.0, 0.2, 0.5, 0.8, 1.0]
    Range: [0, 1]

    Step 1: Subtract mean (0.5)
    [0.0-0.5, 0.2-0.5, 0.5-0.5, 0.8-0.5, 1.0-0.5]
    = [-0.5, -0.3, 0.0, 0.3, 0.5]
    Range: [-0.5, 0.5]
    Mean: 0

    Step 2: Divide by std (0.5)
    [-0.5/0.5, -0.3/0.5, 0.0/0.5, 0.3/0.5, 0.5/0.5]
    = [-1.0, -0.6, 0.0, 0.6, 1.0]
    Range: [-1, 1]
    Std: 1

    INTERPRETATION:
    - Value -1.0: Pure black (darkest possible)
    - Value  0.0: Middle gray (neutral)
    - Value +1.0: Pure white (brightest possible)

    WHY THESE SPECIFIC VALUES (mean=0.5, std=0.5)?

    With rescaled values in [0, 1]:
    normalized = (pixel - 0.5) / 0.5
              = 2 * pixel - 1

    This maps:
    - 0 (black) → 2*0 - 1 = -1
    - 0.5 (gray) → 2*0.5 - 1 = 0
    - 1 (white) → 2*1 - 1 = 1

    Perfect symmetric range: [-1, 1]

    CHANNEL-WISE NORMALIZATION:

    Each RGB channel is normalized independently:

    Before:
    R: [0.2, 0.5, 0.8]  Mean: 0.5
    G: [0.1, 0.4, 0.7]  Mean: 0.4
    B: [0.3, 0.6, 0.9]  Mean: 0.6

    After (with mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]):
    R: [-0.6, 0.0, 0.6]  Mean: 0.0
    G: [-0.8, -0.2, 0.4]  Mean: -0.13 (approximately 0)
    B: [-0.4, 0.2, 0.8]  Mean: 0.2 (approximately 0)

    Each channel now has mean ≈ 0, std ≈ 1

    WHY THIS HELPS TRAINING:

    1. GRADIENT FLOW:
       - Centered data (mean=0) → gradients flow evenly
       - Without centering → gradients biased toward one direction

    2. NUMERICAL STABILITY:
       - Values in [-1, 1] → no overflow/underflow
       - Values in [0, 255] → might cause overflow in deep networks

    3. LEARNING RATE:
       - Normalized data → same learning rate works for all features
       - Unnormalized → need different learning rates (hard to tune)

    4. ACTIVATION FUNCTIONS:
       - Many activations (tanh, sigmoid) work best with inputs near 0
       - Normalized data → activations in their optimal range
    """

    # Convert mean and std to numpy arrays
    # This allows broadcasting across image dimensions
    #
    # If mean is a list [0.5, 0.5, 0.5]:
    # np.array converts it to shape (3,)
    # Broadcasting will align it with image shape [224, 224, 3]
    #
    # BROADCASTING EXAMPLE:
    # image shape: [224, 224, 3]
    # mean shape: [3]
    #
    # NumPy automatically expands mean to [1, 1, 3]
    # Then broadcasts to [224, 224, 3]
    # So each channel gets its own mean value
    #
    # dtype=image.dtype ensures consistency (both float32)
    mean = np.array(mean, dtype=image.dtype)
    std = np.array(std, dtype=image.dtype)

    # Apply normalization formula: (image - mean) / std
    #
    # STEP BY STEP:
    #
    # 1. image - mean:
    #    Subtract mean from each pixel
    #    If image is [224, 224, 3] and mean is [0.5, 0.5, 0.5]:
    #    - All R channel pixels subtract 0.5
    #    - All G channel pixels subtract 0.5
    #    - All B channel pixels subtract 0.5
    #    Result: Image centered at 0
    #
    # 2. (image - mean) / std:
    #    Divide by std to scale variance to 1
    #    If std is [0.5, 0.5, 0.5]:
    #    - All centered pixels divided by 0.5
    #    - This is equivalent to multiplying by 2
    #    Result: Image with mean≈0, std≈1
    #
    # COMPLETE EXAMPLE FOR ONE PIXEL:
    # Original: [128, 200, 64] (uint8)
    # After rescale: [0.502, 0.784, 0.251] (float32, divide by 255)
    # After normalize:
    #   R: (0.502 - 0.5) / 0.5 = 0.004
    #   G: (0.784 - 0.5) / 0.5 = 0.568
    #   B: (0.251 - 0.5) / 0.5 = -0.498
    # Result: [0.004, 0.568, -0.498]
    #
    # This pixel is now:
    # - Roughly neutral red (0.004 ≈ 0)
    # - Moderately bright green (0.568)
    # - Darker blue (-0.498)
    image = (image - mean) / std

    return image


# ============================================================================
# COMPLETE IMAGE PROCESSING PIPELINE
# ============================================================================


def process_images(
    images: List[Image.Image],
    size: Tuple[int, int],
    resample: Optional[Resampling] = None,
    rescale_factor: float = 1 / 255.0,
    image_mean: List[float] = IMAGENET_STANDARD_MEAN,
    image_std: List[float] = IMAGENET_STANDARD_STD,
) -> List[np.ndarray]:
    """
    Complete end-to-end image preprocessing pipeline for vision transformers.

    This function chains all preprocessing steps in the correct order:
    1. Resize → Standard dimensions
    2. Convert to numpy → From PIL to array
    3. Rescale → [0, 255] to [0, 1]
    4. Normalize → Mean=0, Std=1
    5. Transpose → HWC to CHW format

    PIPELINE FLOW:

    Input: PIL Image (any size, RGB, uint8)
           ↓
    [STEP 1: RESIZE]
           ↓
    PIL Image (224×224, RGB, uint8)
           ↓
    [STEP 2: TO NUMPY]
           ↓
    NumPy array [224, 224, 3] uint8 [0-255]
           ↓
    [STEP 3: RESCALE]
           ↓
    NumPy array [224, 224, 3] float32 [0-1]
           ↓
    [STEP 4: NORMALIZE]
           ↓
    NumPy array [224, 224, 3] float32 [-1, 1]
           ↓
    [STEP 5: TRANSPOSE]
           ↓
    NumPy array [3, 224, 224] float32 [-1, 1]
           ↓
    Output: Ready for vision transformer!

    Args:
        images: List of PIL Images
               Can be any size, any aspect ratio
               EXAMPLE: [Image(640×480), Image(1920×1080), Image(224×224)]

        size: Target size as (height, width)
             Note: This is (H, W), but PIL resize uses (W, H)!
             EXAMPLE: (224, 224) for standard vision transformer

        resample: Resampling method for resize
                 RECOMMENDED: Resampling.BICUBIC (high quality)
                 Default: None (PIL chooses default)

        rescale_factor: Factor to scale pixel values
                       Default: 1/255.0 (converts uint8 to [0,1])

                       WHY 1/255.0?
                       - uint8 range: 0 to 255
                       - Target range: 0.0 to 1.0
                       - Formula: pixel_float = pixel_uint8 / 255
                                            = pixel_uint8 * (1/255.0)

        image_mean: Mean values for normalization
                   Default: [0.5, 0.5, 0.5] (ImageNet standard)
                   One value per channel (RGB)

        image_std: Std values for normalization
                  Default: [0.5, 0.5, 0.5] (ImageNet standard)
                  One value per channel (RGB)

    Returns:
        List of preprocessed images
        Each image: NumPy array [Channels, Height, Width] float32
        EXAMPLE: [np.array([3, 224, 224]), np.array([3, 224, 224]), ...]
        Values: Approximately [-1, 1] range

    COMPLETE EXAMPLE TRACE:

    Input:
    - images = [cat_photo.jpg] (4000×3000 pixels, RGB)
    - size = (224, 224)

    STEP 1: Resize
    [Image(4000×3000)] → [Image(224×224)]
    Still PIL Image, still uint8

    STEP 2: To NumPy
    [Image(224×224)] → [np.array(224, 224, 3) uint8]
    Example values: [[128, 200, 64], [130, 195, 60], ...]

    STEP 3: Rescale
    uint8 [0-255] → float32 [0-1]
    [[128, 200, 64], ...] → [[0.502, 0.784, 0.251], ...]

    STEP 4: Normalize
    [0-1] with mean=0.5, std=0.5 → [-1, 1] with mean≈0, std≈1
    [[0.502, 0.784, 0.251], ...] → [[0.004, 0.568, -0.498], ...]

    STEP 5: Transpose
    [H, W, C] → [C, H, W]
    [224, 224, 3] → [3, 224, 224]

    WHY TRANSPOSE TO CHW?

    PyTorch and most deep learning frameworks expect:
    - Channels first: [C, H, W]
    - EXAMPLE: [3, 224, 224] means "3 channels, each 224×224"

    PIL and NumPy naturally use:
    - Channels last: [H, W, C]
    - EXAMPLE: [224, 224, 3] means "224×224 image with 3 channels per pixel"

    We transpose to match PyTorch's expectation.

    MEMORY LAYOUT:

    HWC format (channels last):
    [R0, G0, B0, R1, G1, B1, R2, G2, B2, ...]
    ↑ pixel 0 ↑ ↑ pixel 1 ↑ ↑ pixel 2 ↑

    CHW format (channels first):
    [R0, R1, R2, ..., G0, G1, G2, ..., B0, B1, B2, ...]
    ↑ all reds ↑      ↑ all greens ↑   ↑ all blues ↑

    CHW is better for convolutions (process one channel at a time).
    """

    # Extract height and width from size tuple
    # Remember: size is (height, width)
    # But PIL's resize needs (width, height)!
    height, width = size

    # STEP 1: RESIZE ALL IMAGES
    # Input: List of PIL Images (various sizes)
    # Output: List of PIL Images (all 224×224)
    #
    # List comprehension applies resize to each image
    #
    # EXAMPLE:
    # images = [Image(640×480), Image(1920×1080)]
    # After resize: [Image(224×224), Image(224×224)]
    #
    # Note: resize() expects (width, height), so we pass (width, height)
    images_resized = [
        resize(image=image, size=(width, height), resample=resample) for image in images
    ]

    # STEP 2: CONVERT PIL TO NUMPY
    # Input: List of PIL Images
    # Output: List of NumPy arrays [H, W, C] uint8
    #
    # np.array(image) converts PIL Image to NumPy array
    # Automatically handles RGB format
    #
    # EXAMPLE:
    # PIL Image(224×224, mode='RGB')
    # → np.array shape [224, 224, 3] dtype uint8
    #
    # Each pixel: [R, G, B] in range [0, 255]
    images_np = [np.array(image) for image in images_resized]

    # STEP 3: RESCALE TO [0, 1]
    # Input: List of arrays [H, W, C] uint8 [0-255]
    # Output: List of arrays [H, W, C] float32 [0-1]
    #
    # rescale() multiplies by 1/255.0 and converts to float32
    #
    # BEFORE: [[128, 200, 64], [130, 195, 60], ...]
    # AFTER: [[0.502, 0.784, 0.251], [0.510, 0.765, 0.235], ...]
    #
    # WHY np.dtype(np.float32)?
    # Explicitly specifies the dtype to avoid type issues
    # Some versions of NumPy are picky about dtype specification
    images_scaled = [
        rescale(image, scale=rescale_factor, dtype=np.dtype(np.float32))
        for image in images_np
    ]

    # STEP 4: NORMALIZE TO MEAN=0, STD=1
    # Input: List of arrays [H, W, C] float32 [0-1]
    # Output: List of arrays [H, W, C] float32 [-1, 1]
    #
    # normalize() applies (pixel - mean) / std
    # With mean=0.5, std=0.5, this becomes: 2*pixel - 1
    #
    # BEFORE: [[0.502, 0.784, 0.251], ...]
    # AFTER: [[0.004, 0.568, -0.498], ...]
    #
    # Interpretation:
    # - 0.004: Neutral red (very close to 0 mean)
    # - 0.568: Bright green (above mean)
    # - -0.498: Dark blue (below mean)
    images_normalized = [
        normalize(image, mean=image_mean, std=image_std) for image in images_scaled
    ]

    # STEP 5: TRANSPOSE FROM HWC TO CHW
    # Input: List of arrays [H, W, C] float32
    # Output: List of arrays [C, H, W] float32
    #
    # .transpose(2, 0, 1) rearranges dimensions:
    # Axis 2 (C) → Axis 0
    # Axis 0 (H) → Axis 1
    # Axis 1 (W) → Axis 2
    #
    # BEFORE: [224, 224, 3]
    #         Dimension order: (Height, Width, Channels)
    #
    # AFTER: [3, 224, 224]
    #        Dimension order: (Channels, Height, Width)
    #
    # VISUAL REPRESENTATION:
    #
    # HWC format:
    # For each (h, w) position, we have [R, G, B]
    # image[h, w, :] = [R_value, G_value, B_value]
    #
    # CHW format:
    # For each channel c, we have an [H, W] plane
    # image[0, :, :] = all R values
    # image[1, :, :] = all G values
    # image[2, :, :] = all B values
    #
    # WHY PyTorch PREFERS CHW:
    # Convolution operations process one channel at a time
    # CHW format has all channel data contiguous in memory
    # This is more cache-friendly for convolutions
    images_chw = [image.transpose(2, 0, 1) for image in images_normalized]

    # Return the fully preprocessed images
    # Ready to be stacked into a batch and converted to PyTorch tensor
    return images_chw


# ============================================================================
# PALIGEMMA PROCESSOR: COMPLETE MULTIMODAL PREPROCESSING
# ============================================================================


class PaliGemmaProcessor:
    """
    Complete preprocessing pipeline for PaliGemma multimodal inputs.

    Handles both:
    1. IMAGE PROCESSING: PIL Image → Normalized tensor [B, C, H, W]
    2. TEXT PROCESSING: String prompt → Token IDs [B, Seq_Len]

    REAL-WORLD ANALOGY:
    Like a restaurant kitchen that prepares both:
    - Food (images): wash, cut, cook according to recipe
    - Drinks (text): measure, mix, serve in proper glass

    Both must be prepared correctly for the customer (model) to enjoy!

    SPECIAL TOKEN HANDLING:

    PaliGemma uses several special tokens:
    1. <image>: Marks where image patches go (×256)
    2. <bos>: Beginning of sequence
    3. <loc0000>-<loc1023>: Bounding box coordinates (for detection)
    4. <seg000>-<seg127>: Segmentation masks (for segmentation)

    EXAMPLE USE CASES:

    Image Captioning:
    Input: image.jpg, "describe"
    Output: "<image>×256<bos>describe\n" → "A cat sitting on a mat"

    Visual Question Answering:
    Input: image.jpg, "What color is the car?"
    Output: "<image>×256<bos>What color is the car?\n" → "red"

    Object Detection:
    Input: image.jpg, "detect dogs"
    Output: "<image>×256<bos>detect dogs\n" → "<loc0150><loc0200><loc0350><loc0400>"
    (Returns bounding box coordinates)

    Segmentation:
    Input: image.jpg, "segment person"
    Output: "<image>×256<bos>segment person\n" → "<seg001><seg005><seg012>..."
    (Returns segmentation mask tokens)
    """

    # Special token for marking image positions
    # This will be replaced with actual image patch embeddings
    IMAGE_TOKEN = "<image>"

    def __init__(self, tokenizer, num_image_tokens: int, image_size: int):
        """
        Initialize the PaliGemma processor.

        Args:
            tokenizer: HuggingFace tokenizer (handles text → token IDs)
                      Usually a SentencePiece or WordPiece tokenizer

            num_image_tokens: Number of tokens per image
                             EXAMPLE: 256 for 16×16 grid of patches
                             Calculated as: (image_size / patch_size)²

            image_size: Input image resolution
                       EXAMPLE: 224 for 224×224 images
                       Must match vision encoder's expected size

        WHAT THIS DOES:
        1. Configures tokenizer with special tokens
        2. Adds location tokens for object detection
        3. Adds segmentation tokens for segmentation
        4. Stores image processing parameters
        """

        # Store number of image tokens (e.g., 256)
        # This is how many <image> tokens we'll add to each prompt
        self.image_seq_length = num_image_tokens

        # Store expected image size (e.g., 224)
        # All images will be resized to (image_size × image_size)
        self.image_size = image_size

        # Add <image> token to tokenizer's vocabulary
        #
        # WHY?
        # The pre-trained tokenizer doesn't know about <image> token
        # We need to add it as a special token (won't be split during tokenization)
        #
        # EXAMPLE:
        # Before: tokenizer("The <image> shows") → ["The", "<", "image", ">", "shows"]
        # After: tokenizer("The <image> shows") → ["The", "<image>", "shows"]
        #
        # "additional_special_tokens" means it's treated atomically
        tokens_to_add = {"additional_special_tokens": [self.IMAGE_TOKEN]}
        tokenizer.add_special_tokens(tokens_to_add)

        # Add location tokens for object detection
        # <loc0000> to <loc1023> = 1024 tokens
        #
        # WHY 1024?
        # Images are divided into 32×32 grid for localization
        # Each coordinate can be 0-31, so we need 32×32 = 1024 locations
        #
        # FORMAT: <locXXXX> where XXXX is 4-digit number
        # EXAMPLE: <loc0150>, <loc0723>, <loc1023>
        #
        # USAGE:
        # Bounding box: [<loc0100>, <loc0150>, <loc0300>, <loc0350>]
        #               [x_min,     y_min,     x_max,     y_max]
        #
        # In actual coordinates:
        # x_min = 100/32 = 3.125 grid cells from left
        # y_min = 150/32 = 4.69 grid cells from top
        # etc.
        EXTRA_TOKENS = [
            f"<loc{i:04d}>"
            for i in range(1024)  # 0000 to 1023
        ]

        # Add segmentation tokens for pixel-level segmentation
        # <seg000> to <seg127> = 128 tokens
        #
        # WHY 128?
        # Segmentation masks are encoded using 128 possible segment IDs
        # Each token represents a different segment/object instance
        #
        # FORMAT: <segXXX> where XXX is 3-digit number
        # EXAMPLE: <seg000>, <seg042>, <seg127>
        #
        # USAGE:
        # Output might be: "<seg001><seg001><seg002><seg001>..."
        # Each token corresponds to a pixel or patch
        # <seg001> might mean "this pixel is part of person #1"
        # <seg002> might mean "this pixel is part of cat #2"
        EXTRA_TOKENS += [
            f"<seg{i:03d}>"
            for i in range(128)  # 000 to 127
        ]

        # Add all extra tokens to tokenizer
        # These are regular tokens (not special), but won't be split
        tokenizer.add_tokens(EXTRA_TOKENS)

        # Get the token ID for <image>
        # We need this to identify where image embeddings should go
        #
        # EXAMPLE:
        # If <image> is the 256000th token in vocab:
        # self.image_token_id = 256000
        #
        # Later we'll use this to find <image> tokens in input_ids
        # and replace them with actual image patch embeddings
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.IMAGE_TOKEN)

        # Disable automatic BOS/EOS token addition
        #
        # WHY?
        # We manually add <bos> in the exact position required by PaliGemma
        # We don't want the tokenizer to add extra BOS/EOS tokens
        #
        # PaliGemma format: <image>×256 + <bos> + prompt + \n
        # We control this format exactly in add_image_tokens_to_prompt()
        tokenizer.add_bos_token = False
        tokenizer.add_eos_token = False

        # Store configured tokenizer
        self.tokenizer = tokenizer

    def __call__(
        self,
        text: List[str],
        images: List[Image.Image],
        padding: str = "longest",
        truncation: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Main processing method: preprocess images and text for PaliGemma.

        This is called when you use: processor(text=..., images=...)

        COMPLETE PIPELINE:

        1. IMAGE PATH:
           PIL Image → Resize → Rescale → Normalize → Transpose → Tensor
           [any size] → [224×224] → [0-1] → [-1,1] → [C,H,W] → [B,C,H,W]

        2. TEXT PATH:
           String → Add image tokens → Tokenize → Tensor
           "describe" → "<image>×256<bos>describe\n" → [256000, 256000, ..., 1234, 5678, 9012, 13] → [B, Seq]

        Args:
            text: List of text prompts
                 EXAMPLE: ["What is in this image?"]
                 Currently only supports batch_size=1

            images: List of PIL Images
                   EXAMPLE: [Image.open("cat.jpg")]
                   Currently only supports batch_size=1

            padding: How to pad sequences in batch
                    "longest": Pad to longest sequence in batch
                    "max_length": Pad to model's max length
                    False: No padding

            truncation: Whether to truncate long sequences
                       True: Cut off tokens beyond max length
                       False: Keep all tokens (may cause errors)

        Returns:
            Dictionary containing:
            {
                "pixel_values": Tensor [Batch, Channels, Height, Width]
                               EXAMPLE: [1, 3, 224, 224]
                               Normalized image ready for vision encoder

                "input_ids": Tensor [Batch, Seq_Len]
                            EXAMPLE: [1, 267]
                            Token IDs including image tokens

                "attention_mask": Tensor [Batch, Seq_Len]
                                 EXAMPLE: [1, 267]
                                 1 = valid token, 0 = padding
            }

        COMPLETE EXAMPLE:

        Input:
        - text = ["What color is the car?"]
        - images = [PIL Image of a red car]

        Processing:

        IMAGE SIDE:
        1. Load image (1920×1080)
        2. Resize to 224×224
        3. Convert to numpy [224, 224, 3]
        4. Rescale to [0, 1]
        5. Normalize to [-1, 1]
        6. Transpose to [3, 224, 224]
        7. Stack to [1, 3, 224, 224]
        8. Convert to tensor

        TEXT SIDE:
        1. Original: "What color is the car?"
        2. Format: "<image>×256<bos>What color is the car?\n"
        3. Tokenize: [256000, 256000, ..., 256000, 2, 1841, 2036, 338, 278, 1559, 29973, 13]
                     └── 256 image tokens ──┘ └─ <bos> ─┘ └──── text tokens ────┘ └─ \n ─┘
        4. Create attention mask: [1, 1, ..., 1] (all valid)

        Output:
        {
            "pixel_values": tensor([[...]]) shape [1, 3, 224, 224],
            "input_ids": tensor([[256000, 256000, ..., 2, 1841, ...]]) shape [1, 267],
            "attention_mask": tensor([[1, 1, ..., 1]]) shape [1, 267]
        }

        The model will:
        1. Process image through vision encoder → 256 patch embeddings
        2. Replace the 256 image tokens with these embeddings
        3. Process combined sequence through language model
        4. Generate response: "red"
        """

        # Validate batch size is 1
        #
        # WHY THIS RESTRICTION?
        # Current implementation is simplified for single image/text pairs
        # Batching requires more complex padding and alignment logic
        #
        # For production, you'd want to support arbitrary batch sizes
        assert len(images) == 1 and len(text) == 1, (
            f"Received {len(images)} images for {len(text)} prompts. "
            "Expected exactly 1 image and 1 prompt."
        )

        # ====================================================================
        # IMAGE PROCESSING PIPELINE
        # ====================================================================

        # Process images through complete pipeline
        #
        # Input: List[PIL.Image]
        # Output: List[np.ndarray] each [3, 224, 224] float32
        #
        # Steps inside process_images():
        # 1. Resize to (224, 224)
        # 2. Convert to numpy
        # 3. Rescale [0-255] → [0-1]
        # 4. Normalize to mean=0, std=1
        # 5. Transpose [H,W,C] → [C,H,W]
        pixel_values = process_images(
            images,
            size=(self.image_size, self.image_size),  # (224, 224)
            resample=Resampling.BICUBIC,  # High-quality resize
            rescale_factor=1 / 255.0,  # uint8 → float
            image_mean=IMAGENET_STANDARD_MEAN,  # [0.5, 0.5, 0.5]
            image_std=IMAGENET_STANDARD_STD,  # [0.5, 0.5, 0.5]
        )

        # Stack list of arrays into batch
        #
        # Before: [array([3, 224, 224]), array([3, 224, 224]), ...]
        # After: array([batch_size, 3, 224, 224])
        #
        # axis=0 means stack along new first dimension (batch)
        #
        # EXAMPLE:
        # If batch_size=1:
        # [np.array([3, 224, 224])] → np.array([1, 3, 224, 224])
        pixel_values = np.stack(pixel_values, axis=0)

        # Convert to PyTorch tensor
        #
        # NumPy array [1, 3, 224, 224] float32
        # → PyTorch tensor [1, 3, 224, 224] float32
        #
        # WHY?
        # PyTorch models expect torch.Tensor, not numpy.ndarray
        # Also enables GPU computation (can call .to('cuda') later)
        pixel_values = torch.tensor(pixel_values, dtype=torch.float32)

        # ====================================================================
        # TEXT PROCESSING PIPELINE
        # ====================================================================

        # Format each prompt with image tokens
        #
        # Input: ["What is this?"]
        # Output: ["<image><image>...<image><bos>What is this?\n"]
        #          └──── 256 times ────┘
        #
        # The add_image_tokens_to_prompt() function:
        # - Prepends 256 <image> tokens
        # - Adds <bos> token
        # - Appends the user's prompt
        # - Adds mandatory trailing \n
        input_strings = [
            add_image_tokens_to_prompt(
                prefix_prompt=prompt,  # User's text
                bos_token=self.tokenizer.bos_token,  # "<bos>"
                image_seq_len=self.image_seq_length,  # 256
                image_token=self.IMAGE_TOKEN,  # "<image>"
            )
            for prompt in text
        ]

        # Tokenize the formatted strings
        #
        # Input: ["<image><image>...<bos>What is this?\n"]
        # Output: {
        #     "input_ids": [[256000, 256000, ..., 2, 1841, 338, 445, 29973, 13]],
        #     "attention_mask": [[1, 1, ..., 1, 1, 1, 1, 1, 1]]
        # }
        #
        # TOKENIZATION PROCESS:
        # 1. Split into tokens: ["<image>", "<image>", ..., "<bos>", "What", "is", "this", "?", "\n"]
        # 2. Convert to IDs: [256000, 256000, ..., 2, 1841, 338, 445, 29973, 13]
        # 3. Create attention mask: [1, 1, ..., 1] (all valid, no padding)
        #
        # return_tensors="pt":
        #   Return PyTorch tensors (not lists)
        #
        # padding="longest":
        #   Pad all sequences to match longest in batch
        #   (Not needed here since batch_size=1)
        #
        # truncation=True:
        #   If sequence exceeds max_length, truncate it
        inputs = self.tokenizer(
            input_strings,
            return_tensors="pt",  # PyTorch tensors
            padding=padding,  # Padding strategy
            truncation=truncation,  # Truncate long sequences
        )

        # Combine image and text data into single dictionary
        #
        # pixel_values: Image tensor [1, 3, 224, 224]
        # **inputs: Unpacks to input_ids and attention_mask
        #
        # Final output:
        # {
        #     "pixel_values": tensor([1, 3, 224, 224]),
        #     "input_ids": tensor([1, 267]),
        #     "attention_mask": tensor([1, 267])
        # }
        #
        # This dictionary is ready to be passed to the PaliGemma model:
        # outputs = model(**processor_output)
        return {"pixel_values": pixel_values, **inputs}
