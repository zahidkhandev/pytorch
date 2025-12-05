"""
================================================================================
SIGLIP VISION ENCODER: THE "EYE" OF PALIGEMMA
================================================================================

SigLIP (Sigmoid Loss for Language-Image Pre-training) is a vision transformer
that converts images into patch embeddings. It's the visual perception system
for PaliGemma.

WHAT DOES IT DO?

Input: RGB image (e.g., 224×224 pixels)
Output: Sequence of patch embeddings (e.g., 256 vectors, each 1152-dim)

REAL-WORLD ANALOGY:
Imagine reading a comic book:
- Original image: Full comic panel
- Patches: Dividing the panel into a 16×16 grid
- Embeddings: Understanding what's in each grid cell
- Attention: Understanding how grid cells relate to each other

ARCHITECTURE OVERVIEW:

┌─────────────────────────────────────────────────────────────┐
│                    INPUT IMAGE                              │
│                  [Batch, 3, 224, 224]                       │
│                   (RGB photograph)                          │
└──────────────────────┬──────────────────────────────────────┘
                       ↓
           ┌───────────────────────┐
           │  PATCH EMBEDDING      │
           │  (Conv2d)             │
           │  Divide into 16×16    │
           │  patches              │
           └───────────┬───────────┘
                       ↓
           ┌───────────────────────┐
           │  POSITION EMBEDDING   │
           │  Add location info    │
           └───────────┬───────────┘
                       ↓
           ┌───────────────────────┐
           │  TRANSFORMER LAYER 1  │
           │  (Attention + MLP)    │
           └───────────┬───────────┘
                       ↓
                      ...
                       ↓
           ┌───────────────────────┐
           │  TRANSFORMER LAYER 12 │
           │  (Attention + MLP)    │
           └───────────┬───────────┘
                       ↓
           ┌───────────────────────┐
           │  FINAL LAYER NORM     │
           └───────────┬───────────┘
                       ↓
┌─────────────────────────────────────────────────────────────┐
│                  OUTPUT EMBEDDINGS                          │
│                [Batch, 256, 1152]                           │
│              (256 patch descriptions)                       │
└─────────────────────────────────────────────────────────────┘

KEY DIFFERENCES FROM STANDARD VISION TRANSFORMERS (like ViT):

1. NO CLS TOKEN:
   - ViT: Uses a special [CLS] token for classification
   - SigLIP: All patch tokens are equal, no special token

2. SIGMOID LOSS:
   - ViT: Trained with softmax cross-entropy
   - SigLIP: Trained with sigmoid loss (better for contrastive learning)

3. EFFICIENT SCALING:
   - SigLIP can handle larger batch sizes and more efficient training

Author: Based on SigLIP paper (https://arxiv.org/abs/2303.15343)
================================================================================
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

# ============================================================================
# CONFIGURATION: BLUEPRINT FOR THE VISION MODEL
# ============================================================================


class SiglipVisionConfig:
    """
    Configuration class for SigLIP Vision Encoder.

    This stores all the hyperparameters needed to build the vision model.
    Think of it as a blueprint or recipe with all the measurements.

    ANALOGY:
    Like a recipe card:
    - hidden_size: How many cups of flour
    - num_layers: How long to bake
    - num_heads: How many eggs

    All the numbers needed to recreate the exact same model.
    """

    def __init__(
        self,
        hidden_size=768,  # Embedding dimension (d_model)
        intermediate_size=3072,  # FFN hidden size (typically 4 * hidden_size)
        num_hidden_layers=12,  # Number of transformer encoder layers
        num_attention_heads=12,  # Number of attention heads
        num_channels=3,  # RGB channels
        image_size=224,  # Input image size (224x224)
        patch_size=16,  # Size of each patch (16x16)
        layer_norm_eps=1e-6,  # Epsilon for layer normalization
        attention_dropout=0.0,  # Dropout rate for attention
        num_image_tokens: int | None = None,  # Number of output image tokens
        projection_dim: int | None = None,  # Projection dimension for PaliGemma
        **kwargs,
    ) -> None:
        """
        Initialize the vision configuration.

        Args:
            hidden_size: Dimension of embeddings throughout the model
                        EXAMPLE: 768 for base model, 1152 for large
                        This is the "width" of the network

            intermediate_size: Hidden dimension in feed-forward network
                              Usually 4× hidden_size
                              EXAMPLE: 3072 = 4 × 768
                              Expansion provides more capacity

            num_hidden_layers: Number of transformer encoder layers
                              EXAMPLE: 12 for base, 24 for large
                              More layers = deeper understanding

            num_attention_heads: Number of attention heads per layer
                                EXAMPLE: 12 heads for base model
                                Must divide hidden_size evenly
                                768 / 12 = 64 dimensions per head

            num_channels: Number of input image channels
                         3 for RGB (Red, Green, Blue)
                         1 for grayscale

            image_size: Input image resolution (height = width)
                       Common values: 224, 384, 512
                       EXAMPLE: 224 means 224×224 pixels
                       Larger = more detail, but slower

            patch_size: Size of each image patch
                       Common values: 14, 16
                       EXAMPLE: 16 means 16×16 pixel patches
                       Smaller patches = more detail, more computation

            layer_norm_eps: Small constant for numerical stability in LayerNorm
                           Prevents division by zero
                           EXAMPLE: 1e-6 = 0.000001
                           Formula: (x - mean) / (sqrt(var + eps))

            attention_dropout: Dropout probability for attention weights
                              0.0 = no dropout (common for vision)
                              0.1 = drop 10% of attention connections
                              Prevents overfitting

            num_image_tokens: Number of output patch tokens
                             Usually (image_size / patch_size)²
                             EXAMPLE: (224 / 16)² = 14² = 196
                             If None, calculated automatically

            projection_dim: Dimension for projecting to language space
                           Used by PaliGemma's multimodal projector
                           EXAMPLE: 2048 to match Gemma's hidden_size
                           If None, no projection (use hidden_size directly)

        EXAMPLE CONFIGURATIONS:

        SigLIP-Base (default):
            hidden_size=768, num_layers=12, num_heads=12
            image_size=224, patch_size=16
            → 196 patches, 768-dim each
            → ~87M parameters

        SigLIP-Large:
            hidden_size=1152, num_layers=27, num_heads=16
            image_size=384, patch_size=14
            → 729 patches, 1152-dim each
            → ~304M parameters

        CALCULATING NUMBER OF PATCHES:

        Formula: num_patches = (image_size / patch_size)²

        Example 1: 224×224 image, 16×16 patches
            (224 / 16)² = 14² = 196 patches

        Example 2: 224×224 image, 14×14 patches
            (224 / 14)² = 16² = 256 patches

        Example 3: 384×384 image, 14×14 patches
            (384 / 14)² = 27.43² ≈ 752 patches (needs padding)

        MEMORY CONSIDERATIONS:

        For batch_size=1, image_size=224, patch_size=16, hidden_size=768:
        - Input image: 1 × 3 × 224 × 224 × 4 bytes = 602 KB
        - Patch embeddings: 1 × 196 × 768 × 4 bytes = 602 KB
        - Attention matrix: 1 × 12 × 196 × 196 × 4 bytes = 1.8 MB
        - Total (with all layers): ~50-100 MB for inference
        """

        # Store all configuration parameters
        # These will be accessed when building the model components

        self.hidden_size = hidden_size  # Embedding dimension
        self.intermediate_size = intermediate_size  # MLP hidden size
        self.num_hidden_layers = num_hidden_layers  # Depth of network
        self.num_attention_heads = num_attention_heads  # Attention heads
        self.num_channels = num_channels  # Input channels (3 for RGB)
        self.image_size = image_size  # Image resolution
        self.patch_size = patch_size  # Patch resolution
        self.layer_norm_eps = layer_norm_eps  # Numerical stability
        self.attention_dropout = attention_dropout  # Regularization
        self.num_image_tokens = num_image_tokens  # Output sequence length
        self.projection_dim = projection_dim  # For multimodal projection


# ============================================================================
# PATCH EMBEDDING: CONVERTING IMAGE TO SEQUENCE OF PATCHES
# ============================================================================


class SiglipVisionEmbeddings(nn.Module):
    """
    Converts an image into a sequence of patch embeddings.

    This is the first step in processing an image through the vision transformer.

    WHAT IT DOES:
    1. Divides image into non-overlapping patches (like a grid)
    2. Converts each patch to a vector (patch embedding)
    3. Adds positional information (where is each patch?)

    VISUAL EXAMPLE:

    Input image (224×224):
    ┌─────────────────────────────┐
    │ 🐱                          │
    │    A photo of a cat        │
    │         on a mat           │
    └─────────────────────────────┘

    After patch embedding (14×14 grid):
    ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
    │🐱│🐱│🐱│🐱│  │  │  │  │  │  │  │  │  │  │
    ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
    │🐱│🐱│🐱│🐱│  │  │  │  │  │  │  │  │  │  │
    ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
    │  │  │  │  │📄│📄│📄│📄│  │  │  │  │  │  │
    ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
    │  │  │  │  │📄│📄│📄│📄│  │  │  │  │  │  │
    └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
    Each cell becomes a 768-dimensional vector!

    WHY PATCHES?

    Full image processing would require:
    - 224 × 224 = 50,176 pixels
    - Attention matrix: 50,176² = 2.5 billion entries!
    - Completely infeasible

    With patches:
    - 14 × 14 = 196 patches
    - Attention matrix: 196² = 38,416 entries
    - Much more manageable!

    TRADE-OFF:
    - Smaller patches: More detail, more computation
    - Larger patches: Less detail, less computation

    16×16 patches are a good balance for most tasks.
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize the patch embedding layer.

        Args:
            config: Vision configuration with all hyperparameters

        Creates:
            1. Patch embedding layer (Conv2d)
            2. Position embedding lookup table
            3. Position IDs buffer (for efficient lookup)
        """
        super().__init__(*args, **kwargs)

        self.config = config
        self.embed_dim = config.hidden_size  # e.g., 768
        self.image_size = config.image_size  # e.g., 224
        self.patch_size = config.patch_size  # e.g., 16

        # ====================================================================
        # PATCH EMBEDDING: Conv2d AS A CLEVER TRICK
        # ====================================================================

        # We use Conv2d to extract patches efficiently!
        #
        # WHY Conv2d FOR PATCHES?
        #
        # Traditional approach (slow):
        # 1. Manually slice image into 16×16 patches
        # 2. Flatten each patch to vector
        # 3. Apply linear transformation
        #
        # Conv2d approach (fast):
        # 1. Use 16×16 kernel with stride 16
        # 2. Each convolution extracts and transforms one patch
        # 3. All patches processed in parallel!
        #
        # MATH:
        # Input: [B, 3, 224, 224]
        # Kernel: [768, 3, 16, 16]
        # Stride: 16 (non-overlapping)
        # Output: [B, 768, 14, 14]
        #         └─ 768-dim embedding for each of 14×14=196 patches
        #
        # HOW IT WORKS:
        #
        # Position (0, 0): Kernel slides over pixels [0:16, 0:16]
        #   → Computes dot product → One 768-dim vector
        #
        # Position (0, 1): Kernel slides to pixels [0:16, 16:32]
        #   → Computes dot product → Another 768-dim vector
        #
        # ...continues for all 14×14 = 196 positions
        #
        # VISUAL:
        # ┌────────┬────────┬────────┐
        # │Patch 0 │Patch 1 │Patch 2 │  Each patch: 16×16 pixels
        # │(0,0)   │(0,16)  │(0,32)  │  Kernel extracts and embeds
        # ├────────┼────────┼────────┤
        # │Patch14 │Patch15 │Patch16 │
        # │(16,0)  │(16,16) │(16,32) │
        # └────────┴────────┴────────┘
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,  # 3 (RGB)
            out_channels=self.embed_dim,  # 768 (embedding size)
            kernel_size=self.patch_size,  # 16×16 kernel
            stride=self.patch_size,  # Stride = patch size (no overlap)
            padding="valid",  # No padding (exact fit)
        )

        # Calculate number of patches
        # Formula: (image_size / patch_size)²
        #
        # EXAMPLE:
        # image_size = 224, patch_size = 16
        # 224 / 16 = 14 patches per side
        # 14² = 196 total patches
        #
        # IMPORTANT:
        # image_size must be divisible by patch_size!
        # Otherwise we'd have partial patches at the edges
        self.num_patches = (self.image_size // self.patch_size) ** 2

        # ====================================================================
        # POSITIONAL EMBEDDINGS: WHERE IS EACH PATCH?
        # ====================================================================

        # Position embeddings are LEARNED vectors that encode patch positions
        #
        # WHY NEEDED?
        # After Conv2d, we flatten patches into a sequence
        # But the model loses spatial information!
        #
        # Without position embeddings:
        # - Patch from top-left looks same as patch from bottom-right
        # - Model can't tell where things are in the image
        #
        # With position embeddings:
        # - Each position gets a unique learned vector
        # - Model learns that "top-left" is different from "bottom-right"
        #
        # EXAMPLE:
        # Patch 0 (top-left): base embedding + position_emb[0]
        # Patch 1 (next to it): base embedding + position_emb[1]
        #
        # The position_emb[0] and position_emb[1] are learned to be different
        # This helps the model understand spatial relationships
        #
        # COMPARISON WITH OTHER POSITION ENCODINGS:
        #
        # Sinusoidal (used in Transformers):
        #   - Fixed mathematical formula
        #   - Good for variable lengths
        #   - Not learned
        #
        # Learned (used here):
        #   - Lookup table of vectors
        #   - Optimized during training
        #   - Can capture complex patterns
        #
        # RoPE (used in Gemma):
        #   - Rotation-based
        #   - Relative positions
        #   - Good for long sequences
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(
            num_embeddings=self.num_positions,  # 196 positions
            embedding_dim=self.embed_dim,  # 768-dim per position
        )

        # Register position IDs as a buffer
        #
        # WHAT IS A BUFFER?
        # - Not a parameter (won't be updated during training)
        # - Saved with model state (will be loaded with model)
        # - Moved to GPU automatically when model.to('cuda') is called
        #
        # WHY USE IT?
        # We always need the same position IDs: [0, 1, 2, ..., 195]
        # No need to recompute them every forward pass
        # Store once and reuse!
        #
        # SHAPE: [1, 196]
        # - Dimension 0: Batch dimension (1, will broadcast to any batch size)
        # - Dimension 1: Sequence dimension (196 positions)
        #
        # EXAMPLE:
        # position_ids = [[0, 1, 2, 3, ..., 195]]
        #
        # When batch_size=4, broadcasting expands it to:
        # [[0, 1, 2, ..., 195],
        #  [0, 1, 2, ..., 195],
        #  [0, 1, 2, ..., 195],
        #  [0, 1, 2, ..., 195]]
        #
        # persistent=False: Don't save in state_dict (can recreate easily)
        self.register_buffer(
            "position_ids",
            torch.arange(self.num_positions).expand((1, -1)),
            persistent=False,
        )

    def forward(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
        """
        Convert image pixels to patch embeddings with positional information.

        Args:
            pixel_values: Preprocessed images
                         Shape: [Batch, Channels, Height, Width]
                         EXAMPLE: [4, 3, 224, 224]
                         Values: Normalized to [-1, 1] range

        Returns:
            Patch embeddings with positions
            Shape: [Batch, Num_Patches, Embed_Dim]
            EXAMPLE: [4, 196, 768]

        COMPLETE TRANSFORMATION PIPELINE:

        Input: [4, 3, 224, 224]
            ↓ Conv2d patch embedding
        [4, 768, 14, 14]
            ↓ Flatten spatial dims
        [4, 768, 196]
            ↓ Transpose
        [4, 196, 768]
            ↓ Add position embeddings
        [4, 196, 768] ← Final output
        """

        # Extract dimensions
        # batch_size: How many images in this batch
        # num_channels: Should be 3 (RGB)
        # height, width: Should both be 224 (or other configured size)
        #
        # EXAMPLE:
        # pixel_values.shape = [4, 3, 224, 224]
        # batch_size = 4
        # height = 224
        # width = 224
        _, _, height, width = pixel_values.shape

        # ====================================================================
        # STEP 1: EXTRACT PATCHES WITH CONVOLUTION
        # ====================================================================

        # Apply convolution to extract and embed patches
        #
        # Input: [Batch, 3, 224, 224]
        # Kernel: [768, 3, 16, 16] (learned weights)
        # Stride: 16
        # Output: [Batch, 768, 14, 14]
        #
        # WHAT HAPPENS:
        # - For each 16×16 patch in the input
        # - Apply the 768 different 16×16×3 filters
        # - Get 768 scalar values (one per filter)
        # - These 768 values are the patch embedding
        #
        # EXAMPLE FOR ONE PATCH:
        # Input patch: [3, 16, 16] (16×16 RGB patch)
        # Filter 0: [3, 16, 16] → dot product → scalar_0
        # Filter 1: [3, 16, 16] → dot product → scalar_1
        # ...
        # Filter 767: [3, 16, 16] → dot product → scalar_767
        #
        # Result: [scalar_0, scalar_1, ..., scalar_767]
        #         This is the 768-dim embedding for this patch!
        #
        # The spatial layout (14×14) shows where each patch came from
        patch_embeds = self.patch_embedding(pixel_values)

        # ====================================================================
        # STEP 2: FLATTEN SPATIAL DIMENSIONS
        # ====================================================================

        # Convert 2D grid of patches into 1D sequence
        #
        # Input: [Batch, 768, 14, 14]
        # Output: [Batch, 768, 196]
        #
        # .flatten(2) means "flatten from dimension 2 onwards"
        # Dimensions: [0=Batch, 1=Channels, 2=Height, 3=Width]
        # Flattening from dim 2: merge dims 2 and 3
        #
        # VISUAL:
        # Before flattening:
        # Dimension 2 (14 rows) ×  Dimension 3 (14 cols)
        # ┌──┬──┬──┬──┐
        # │ 0│ 1│ 2│..│  Each cell is a 768-dim vector
        # ├──┼──┼──┼──┤
        # │14│15│16│..│
        # ├──┼──┼──┼──┤
        # │28│29│30│..│
        # └──┴──┴──┴──┘
        #
        # After flattening:
        # [0, 1, 2, 3, ..., 13, 14, 15, ..., 195]
        # Just a sequence of 196 vectors
        #
        # Reading order: left-to-right, top-to-bottom (like reading text)
        embeddings = patch_embeds.flatten(2)

        # ====================================================================
        # STEP 3: TRANSPOSE TO SEQUENCE-FIRST FORMAT
        # ====================================================================

        # Swap dimensions 1 and 2
        #
        # Input: [Batch, Embed_Dim, Num_Patches]
        #        [4, 768, 196]
        # Output: [Batch, Num_Patches, Embed_Dim]
        #         [4, 196, 768]
        #
        # WHY TRANSPOSE?
        # Transformers expect format: [Batch, Sequence_Length, Feature_Dim]
        # - Sequence_Length: 196 patches
        # - Feature_Dim: 768 embedding size
        #
        # ANALOGY:
        # Before: "For each of 768 features, here are 196 values"
        # After: "For each of 196 patches, here are 768 features"
        #
        # The second format is more natural for sequence processing
        embeddings = embeddings.transpose(1, 2)

        # ====================================================================
        # STEP 4: ADD POSITIONAL EMBEDDINGS
        # ====================================================================

        # Add learned position information to each patch
        #
        # embeddings: [Batch, 196, 768]
        # self.position_ids: [1, 196] (the indices [0,1,2,...,195])
        # self.position_embedding(self.position_ids): [1, 196, 768]
        #
        # WHAT POSITION_EMBEDDING DOES:
        # It's a lookup table with 196 entries, each 768-dim
        # position_ids[i] → position_embedding.weight[i]
        #
        # EXAMPLE:
        # position_ids = [[0, 1, 2, 3, ..., 195]]
        #
        # position_embedding.weight[0]: [0.12, -0.34, 0.56, ..., 0.89]
        # position_embedding.weight[1]: [0.23, -0.45, 0.67, ..., 0.78]
        # position_embedding.weight[2]: [0.34, -0.56, 0.78, ..., 0.67]
        # ...
        #
        # These vectors are learned during training to encode position info
        #
        # BROADCASTING:
        # embeddings: [4, 196, 768]
        # position_emb: [1, 196, 768]
        #
        # Addition broadcasts the position_emb across the batch:
        # All 4 images get the same position embeddings added
        #
        # RESULT:
        # For each patch in each image:
        #   final_embedding = patch_content + position_info
        #
        # Now the model knows both:
        # - What the patch contains (from patch_embedding)
        # - Where the patch is located (from position_embedding)
        embeddings = embeddings + self.position_embedding(self.position_ids)

        # Return final embeddings
        # Shape: [Batch, Num_Patches, Embed_Dim]
        # EXAMPLE: [4, 196, 768]
        #
        # Each of the 196 vectors now contains:
        # - Visual information from that patch
        # - Spatial information about its position
        #
        # Ready to be processed by the transformer encoder!
        return embeddings


# ============================================================================
# FEED-FORWARD NETWORK (MLP): PROCESSING EACH PATCH INDEPENDENTLY
# ============================================================================


class SiglipMLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) / Feed-Forward Network (FFN).

    Applied to each patch independently after attention.

    ARCHITECTURE:
        Input [768-dim]
            ↓ Linear (expand)
        [3072-dim]
            ↓ GELU activation
        [3072-dim]
            ↓ Linear (contract)
        Output [768-dim]

    WHY THIS DESIGN?

    1. EXPANSION (768 → 3072):
       - Gives more capacity for complex transformations
       - 4× expansion is standard (comes from original Transformer paper)
       - More neurons = more expressive power

    2. NON-LINEARITY (GELU):
       - Without activation, two linear layers = one linear layer
       - GELU adds non-linearity, enabling complex functions
       - GELU is smoother than ReLU (better gradients)

    3. CONTRACTION (3072 → 768):
       - Projects back to original dimension
       - Allows residual connection
       - Compresses information learned in expansion

    ANALOGY:
    Like brainstorming:
    - Expand: Generate lots of ideas (3072 dimensions)
    - Activate: Filter and refine ideas (GELU)
    - Contract: Distill to key insights (768 dimensions)

    GELU vs ReLU:

    ReLU: f(x) = max(0, x)
    ┌────────
    │     ╱
    │    ╱
    │   ╱
    └──┴────
       0
    Sharp corner at 0

    GELU: f(x) = x * Φ(x)  where Φ is cumulative normal distribution
    ┌────────
    │     ╱
    │   _╱
    │  ╱
    └─┴─────
      0
    Smooth curve (better gradients)
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize the MLP.

        Args:
            config: Vision configuration

        Creates:
            fc1: First linear layer (expansion)
            fc2: Second linear layer (contraction)
        """
        super().__init__(*args, **kwargs)

        self.config = config

        # First linear layer: Expansion
        # Input: 768-dim → Output: 3072-dim
        #
        # PARAMETERS:
        # Weight matrix: [3072, 768]
        # Bias vector: [3072]
        # Total: 3072 × 768 + 3072 = 2,362,368 parameters
        #
        # COMPUTATION:
        # output = input @ weight.T + bias
        # [B, 196, 768] @ [768, 3072] + [3072]
        # = [B, 196, 3072]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)

        # Second linear layer: Contraction
        # Input: 3072-dim → Output: 768-dim
        #
        # PARAMETERS:
        # Weight matrix: [768, 3072]
        # Bias vector: [768]
        # Total: 768 × 3072 + 768 = 2,360,064 parameters
        #
        # COMPUTATION:
        # output = input @ weight.T + bias
        # [B, 196, 3072] @ [3072, 768] + [768]
        # = [B, 196, 768]
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply feed-forward transformation to each patch.

        Args:
            hidden_states: Patch embeddings after attention
                          Shape: [Batch, Num_Patches, Hidden_Size]
                          EXAMPLE: [4, 196, 768]

        Returns:
            Transformed embeddings (same shape as input)
            Shape: [Batch, Num_Patches, Hidden_Size]
            EXAMPLE: [4, 196, 768]

        PROCESSING FOR ONE PATCH:

        Input: [0.1, -0.2, 0.3, ..., 0.4]  (768 numbers)
            ↓ fc1 (linear transformation)
        [0.5, -0.1, 0.2, 0.9, ..., -0.3]  (3072 numbers)
            ↓ GELU (non-linear activation)
        [0.3, -0.05, 0.1, 0.9, ..., -0.1]  (3072 numbers, transformed)
            ↓ fc2 (linear transformation)
        [0.2, -0.3, 0.4, ..., 0.5]  (768 numbers)

        Each patch processed independently (no interaction between patches)!
        """

        # STEP 1: EXPAND DIMENSION
        #
        # Apply first linear layer
        # [B, 196, 768] → [B, 196, 3072]
        #
        # For each patch (768-dim vector):
        #   output = weights @ input + bias
        #
        # EXAMPLE FOR ONE PATCH:
        # input: [0.1, -0.2, 0.3, ..., 0.4] (768 dims)
        # weights: [3072, 768] matrix
        # output: [0.5, -0.1, 0.2, ..., -0.3] (3072 dims)
        #
        # WHY EXPAND?
        # More dimensions = more capacity to learn complex patterns
        # The network can create rich intermediate representations
        hidden_states = self.fc1(hidden_states)

        # STEP 2: APPLY GELU ACTIVATION
        #
        # GELU (Gaussian Error Linear Unit):
        # f(x) = x * Φ(x)
        # where Φ(x) is the cumulative distribution function of standard normal
        #
        # APPROXIMATE FORMULA (what "tanh" approximation does):
        # f(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
        #
        # BEHAVIOR:
        # - x >> 0: f(x) ≈ x (like identity)
        # - x << 0: f(x) ≈ 0 (like ReLU)
        # - Near 0: Smooth transition (better than ReLU's sharp corner)
        #
        # EXAMPLE VALUES:
        # GELU(-3) ≈ -0.004  (almost zero)
        # GELU(-1) ≈ -0.159
        # GELU(0) = 0
        # GELU(1) ≈ 0.841
        # GELU(3) ≈ 2.996  (almost x)
        #
        # Input: [0.5, -0.1, 0.2, 0.9, ..., -0.3]
        # Output: [0.346, -0.046, 0.116, 0.826, ..., -0.058]
        #
        # Negative values shrunk, positive values kept mostly
        hidden_states = nn.functional.gelu(hidden_states, approximate="tanh")

        # STEP 3: CONTRACT BACK TO ORIGINAL DIMENSION
        #
        # Apply second linear layer
        # [B, 196, 3072] → [B, 196, 768]
        #
        # For each patch (3072-dim vector):
        #   output = weights @ input + bias
        #
        # EXAMPLE FOR ONE PATCH:
        # input: [0.346, -0.046, 0.116, ..., -0.058] (3072 dims)
        # weights: [768, 3072] matrix
        # output: [0.2, -0.3, 0.4, ..., 0.5] (768 dims)
        #
        # WHY CONTRACT?
        # - Return to original dimension for residual connection
        # - Forces network to distill learned information
        # - Output replaces or modifies the input
        hidden_states = self.fc2(hidden_states)

        # Return transformed embeddings
        # Shape: [B, 196, 768] (same as input to MLP)
        #
        # These will be added to the residual in the encoder layer:
        # output = input + MLP(LayerNorm(input))
        return hidden_states


# ============================================================================
# MULTI-HEAD SELF-ATTENTION: FINDING RELATIONSHIPS BETWEEN PATCHES
# ============================================================================


class SiglipAttention(nn.Module):
    """
    Multi-Head Self-Attention for vision patches.

    Allows patches to gather information from other patches.

    REAL-WORLD ANALOGY:
    Looking at a photo of a cat:
    - Patch with cat's ear: "I should pay attention to patches with cat's head"
    - Patch with cat's paw: "I should pay attention to patches with cat's body"
    - Patch with background: "I don't need to pay much attention to other background"

    Each patch learns what other patches are relevant to it!

    WHAT IS ATTENTION?

    For each patch (Query):
    1. Compare with all other patches (Keys)
    2. Compute similarity scores
    3. Use scores to take weighted average of patch content (Values)
    4. Result: Patch enriched with context from relevant patches

    MULTI-HEAD ATTENTION:

    Instead of one attention mechanism, we have multiple (12 heads).
    Each head can focus on different aspects:
    - Head 1: Might focus on color similarities
    - Head 2: Might focus on texture similarities
    - Head 3: Might focus on spatial proximity
    - etc.

    FORMULA:

    Attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V

    Where:
    - Q (Query): "What am I looking for?"
    - K (Key): "What do I contain?"
    - V (Value): "What information should I provide?"
    - d_k: Dimension per head (for scaling)
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize multi-head attention.

        Args:
            config: Vision configuration

        Creates:
            q_proj, k_proj, v_proj: Linear layers for Q, K, V
            out_proj: Output linear layer
        """
        super().__init__(*args, **kwargs)

        self.config = config
        self.embed_dim = config.hidden_size  # 768
        self.num_heads = config.num_attention_heads  # 12

        # Calculate dimension per head
        # Total embedding is split across heads
        # 768 / 12 = 64 dimensions per head
        #
        # WHY SPLIT?
        # Each head gets a "view" of the embedding from different perspective
        # Head 1 sees dims 0-63
        # Head 2 sees dims 64-127
        # ...
        # Head 12 sees dims 704-767
        self.head_dim = self.embed_dim // self.num_heads

        # Scale factor for attention scores
        # 1 / sqrt(head_dim) = 1 / sqrt(64) = 1/8 = 0.125
        #
        # WHY SCALE?
        # Q @ K^T produces values proportional to head_dim
        # Without scaling, softmax becomes too sharp (almost one-hot)
        # Scaling keeps gradients stable
        #
        # EXAMPLE:
        # Unscaled: scores = [50, 45, 48, 52]
        #           softmax ≈ [0.6, 0.05, 0.2, 0.15] (one dominates)
        #
        # Scaled (÷8): scores = [6.25, 5.63, 6.0, 6.5]
        #             softmax ≈ [0.29, 0.18, 0.25, 0.28] (more balanced)
        self.scale = self.head_dim**-0.5

        self.dropout = config.attention_dropout

        # Linear projections for Query, Key, Value
        # Each: [768] → [768]
        #
        # WHY THREE SEPARATE PROJECTIONS?
        # Q, K, V serve different purposes:
        # - Q: Transform input to "query" space (what to look for)
        # - K: Transform input to "key" space (what I contain)
        # - V: Transform input to "value" space (what to provide)
        #
        # Same input, three different representations!
        #
        # PARAMETERS PER PROJECTION:
        # Weight: [768, 768]
        # Bias: [768]
        # Total: 768 × 768 + 768 = 590,592 parameters each
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)  # Key projection
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)  # Value projection
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)  # Query projection

        # Output projection
        # After concatenating all heads, project back
        # [768] → [768]
        #
        # WHY NEEDED?
        # Allows the model to learn how to combine information from different heads
        # Each head might find different patterns, output projection integrates them
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply multi-head self-attention to patch embeddings.

        Args:
            hidden_states: Patch embeddings
                          Shape: [Batch, Num_Patches, Embed_Dim]
                          EXAMPLE: [4, 196, 768]

        Returns:
            Tuple of:
            - attention_output: Contextualized embeddings [B, 196, 768]
            - attention_weights: Attention scores [B, 12, 196, 196]

        COMPLETE ATTENTION PROCESS:

        Input patches: [B, 196, 768]
            ↓ Project to Q, K, V
        Q, K, V: each [B, 196, 768]
            ↓ Reshape for multi-head
        Q, K, V: each [B, 12, 196, 64]
            ↓ Compute Q @ K^T
        Attention scores: [B, 12, 196, 196]
            ↓ Softmax
        Attention probs: [B, 12, 196, 196]
            ↓ Multiply with V
        Attended values: [B, 12, 196, 64]
            ↓ Concatenate heads
        Output: [B, 196, 768]
        """

        # Get input dimensions
        batch_size, seq_len, _ = hidden_states.size()
        # EXAMPLE: batch_size=4, seq_len=196

        # ====================================================================
        # STEP 1: PROJECT TO Q, K, V
        # ====================================================================

        # Apply linear projections to create Query, Key, Value
        #
        # Each projection is a learned linear transformation
        # Same input, three different representations
        #
        # hidden_states: [B, 196, 768]
        # q_proj.weight: [768, 768]
        # query_states: [B, 196, 768]
        #
        # For each patch:
        #   query = W_q @ patch + b_q
        #   key = W_k @ patch + b_k
        #   value = W_v @ patch + b_v
        #
        # EXAMPLE FOR ONE PATCH:
        # patch: [0.1, -0.2, 0.3, ..., 0.4] (768 dims)
        # query: [0.5, -0.1, 0.2, ..., 0.3] (768 dims, different from patch)
        # key: [-0.2, 0.3, -0.1, ..., 0.5] (768 dims, different from both)
        # value: [0.3, 0.4, -0.2, ..., 0.1] (768 dims, different from all)
        query_states = self.q_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        key_states = self.k_proj(hidden_states)

        # ====================================================================
        # STEP 2: RESHAPE FOR MULTI-HEAD ATTENTION
        # ====================================================================

        # Split embedding dimension across heads
        # [B, 196, 768] → [B, 196, 12, 64]
        #
        # .view() reshapes the tensor
        # 768 dimensions split into 12 heads × 64 dims/head
        #
        # VISUAL:
        # Before: [0.1, -0.2, 0.3, 0.4, ..., 0.9] (768 dims)
        #
        # After: [
        #   [0.1, -0.2, ..., (64 dims)],  ← Head 0
        #   [0.3, 0.4, ..., (64 dims)],   ← Head 1
        #   ...
        #   [..., 0.9 (64 dims)]          ← Head 11
        # ]
        query_states = query_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        )

        # ====================================================================
        # STEP 3: TRANSPOSE TO GROUP BY HEADS
        # ====================================================================

        # Rearrange dimensions for efficient computation
        # [B, 196, 12, 64] → [B, 12, 196, 64]
        #
        # .transpose(1, 2) swaps dimensions 1 and 2
        # Now format is: (batch, num_heads, seq_len, head_dim)
        #
        # WHY?
        # Matrix multiplication works on last two dims
        # We want to process all heads in parallel
        #
        # Format [B, 12, 196, 64] means:
        # "For each head, process all 196 patches together"
        query_states = query_states.transpose(1, 2)

        # Same reshaping and transpose for K and V
        value_states = value_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        key_states = key_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # ====================================================================
        # STEP 4: COMPUTE ATTENTION SCORES (Q @ K^T)
        # ====================================================================

        # Compute similarity between each pair of patches
        #
        # Q: [B, 12, 196, 64] (queries)
        # K^T: [B, 12, 64, 196] (transposed keys)
        # Result: [B, 12, 196, 196] (similarity matrix)
        #
        # For each head, for each query patch, for each key patch:
        #   score = query @ key
        #
        # EXAMPLE:
        # Query patch 0 (head 0): [0.1, -0.2, 0.3, ..., 0.4] (64 dims)
        # Key patch 0 (head 0): [0.2, 0.1, -0.3, ..., 0.5] (64 dims)
        #
        # Dot product: 0.1×0.2 + (-0.2)×0.1 + 0.3×(-0.3) + ... + 0.4×0.5
        #            = 0.02 - 0.02 - 0.09 + ... + 0.2
        #            = 5.2 (example value)
        #
        # Scaled: 5.2 × 0.125 = 0.65
        #
        # This score represents how similar/relevant the two patches are
        #
        # key_states.transpose(2, 3):
        #   Swaps last two dimensions: [B, 12, 196, 64] → [B, 12, 64, 196]
        #
        # torch.matmul(query_states, key_states.transpose(2, 3)):
        #   [B, 12, 196, 64] @ [B, 12, 64, 196] = [B, 12, 196, 196]
        #
        # * self.scale:
        #   Multiply by 1/√64 = 0.125 to prevent saturation
        attention_weights = (
            torch.matmul(query_states, key_states.transpose(2, 3)) * self.scale
        )

        # Verify shape is correct
        if attention_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(
                f"Attention weights should be of size: {(batch_size, self.num_heads, seq_len, seq_len)} but is {attention_weights.size()}"
            )

        # ====================================================================
        # STEP 5: SOFTMAX TO GET ATTENTION PROBABILITIES
        # ====================================================================

        # Convert scores to probabilities
        # [B, 12, 196, 196] → [B, 12, 196, 196]
        #
        # Softmax is applied over the last dimension (keys)
        # For each query, we get a probability distribution over all keys
        #
        # EXAMPLE FOR ONE QUERY (one row):
        # Scores: [5.2, 3.1, 8.7, 2.4, ..., 4.5]
        # Softmax: exp(x) / sum(exp(all_x))
        # Probs: [0.15, 0.02, 0.52, 0.01, ..., 0.08]
        #
        # Sum = 1.0 (it's a probability distribution!)
        #
        # INTERPRETATION:
        # - 0.52: Strong attention to patch with score 8.7
        # - 0.15: Moderate attention to patch with score 5.2
        # - 0.01: Weak attention to patch with score 2.4
        #
        # The query "decides" which patches are most relevant
        #
        # dtype=torch.float ensures numerical stability in softmax
        # .to(query_states.dtype) converts back to original dtype
        attention_weights = torch.softmax(
            attention_weights, dim=-1, dtype=torch.float
        ).to(query_states.dtype)

        # ====================================================================
        # STEP 6: APPLY DROPOUT (regularization)
        # ====================================================================

        # Randomly zero out some attention connections during training
        #
        # attention_dropout=0.0 by default (no dropout)
        # If set to 0.1, would randomly zero 10% of attention weights
        #
        # WHY?
        # - Prevents over-reliance on specific connections
        # - Forces model to learn robust patterns
        # - Acts as regularization
        #
        # EXAMPLE WITH dropout=0.1:
        # Before: [0.15, 0.02, 0.52, 0.01, ..., 0.08]
        # After:  [0.15, 0.0, 0.52, 0.01, ..., 0.0]  (some randomly zeroed)
        #
        # During training only! During inference, dropout is disabled
        attention_weights = torch.dropout(
            attention_weights, p=self.dropout, train=self.training
        )

        # ====================================================================
        # STEP 7: APPLY ATTENTION TO VALUES (WEIGHTED SUM)
        # ====================================================================

        # Use attention probabilities to take weighted average of values
        #
        # attention_weights: [B, 12, 196, 196] (probabilities)
        # value_states: [B, 12, 196, 64] (value vectors)
        # Result: [B, 12, 196, 64] (weighted sum of values)
        #
        # For each query position:
        #   output = Σ (attention_prob[i] × value[i])
        #
        # EXAMPLE FOR ONE QUERY:
        # Attention probs: [0.15, 0.02, 0.52, 0.01, ..., 0.08]
        # Value 0: [0.1, -0.2, 0.3, ..., 0.4] (64 dims)
        # Value 1: [0.2, 0.1, -0.3, ..., 0.5] (64 dims)
        # Value 2: [0.3, -0.1, 0.2, ..., 0.6] (64 dims)
        # ...
        #
        # Output:
        #   = 0.15 × [0.1, -0.2, 0.3, ..., 0.4]
        #   + 0.02 × [0.2, 0.1, -0.3, ..., 0.5]
        #   + 0.52 × [0.3, -0.1, 0.2, ..., 0.6]
        #   + ...
        #   = [0.23, -0.08, 0.18, ..., 0.54] (64 dims)
        #
        # This output is a "context-aware" representation:
        # - Mostly influenced by value 2 (weight 0.52)
        # - Slightly influenced by value 0 (weight 0.15)
        # - Barely influenced by value 1 (weight 0.02)
        #
        # The query has successfully gathered relevant information!
        attention_output = torch.matmul(attention_weights, value_states)

        # Verify output shape
        if attention_output.size() != (
            batch_size,
            self.num_heads,
            seq_len,
            self.head_dim,
        ):
            raise ValueError(
                f"attention output should be of size: {(batch_size, self.num_heads, seq_len, self.head_dim)} but is "
                f"{attention_output.size()}"
            )

        # ====================================================================
        # STEP 8: TRANSPOSE BACK TO SEQUENCE-FIRST FORMAT
        # ====================================================================

        # Rearrange from [B, 12, 196, 64] to [B, 196, 12, 64]
        #
        # .transpose(1, 2): Swap head and sequence dimensions
        # .contiguous(): Ensure memory layout is contiguous for next operation
        #
        # WHY CONTIGUOUS?
        # Transpose doesn't move data in memory, just changes indexing
        # Reshape (next step) requires actual contiguous memory
        # .contiguous() rearranges data if needed
        attention_output = attention_output.transpose(1, 2).contiguous()

        # ====================================================================
        # STEP 9: CONCATENATE ALL HEADS
        # ====================================================================

        # Merge all heads back into single embedding
        # [B, 196, 12, 64] → [B, 196, 768]
        #
        # .reshape() concatenates the heads:
        # Head 0 (64 dims) + Head 1 (64 dims) + ... + Head 11 (64 dims)
        # = 12 × 64 = 768 dimensions
        #
        # VISUAL:
        # Before: [
        #   [Head 0: 64 dims],
        #   [Head 1: 64 dims],
        #   ...
        #   [Head 11: 64 dims]
        # ]
        #
        # After: [Head 0 dims | Head 1 dims | ... | Head 11 dims]
        #        └────────────── 768 total dims ──────────────┘
        attention_output = attention_output.reshape(batch_size, seq_len, self.embed_dim)

        # ====================================================================
        # STEP 10: OUTPUT PROJECTION
        # ====================================================================

        # Apply final linear transformation
        # [B, 196, 768] → [B, 196, 768]
        #
        # WHY?
        # Allows model to learn how to integrate information from different heads
        # Each head found different patterns, output projection combines them
        #
        # EXAMPLE:
        # Input: Concatenated heads [768 dims]
        # Weight: [768, 768] matrix (learned)
        # Output: Integrated representation [768 dims]
        #
        # This is the final contextualized representation!
        # Each patch now contains information from relevant patches
        attention_output = self.out_proj(attention_output)

        # Return both the output and attention weights
        # attention_output: Used in forward pass
        # attention_weights: Can be visualized to understand what model attends to
        return attention_output, attention_weights


# ============================================================================
# ENCODER LAYER: ONE COMPLETE TRANSFORMER BLOCK
# ============================================================================


class SiglipEncoderLayer(nn.Module):
    """
    Single transformer encoder layer with Pre-LayerNorm architecture.

    This is one complete "processing step" for the image patches.
    The full encoder stacks multiple of these layers (e.g., 12 layers).

    ARCHITECTURE:

        Input patches
            ↓
        ┌─────────────────────┐
        │  Save as residual   │
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │   LayerNorm         │ ← Normalize before attention
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │   Self-Attention    │ ← Patches interact
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │  Add residual       │ ← Skip connection
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │  Save as residual   │
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │   LayerNorm         │ ← Normalize before MLP
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │   MLP (FFN)         │ ← Process each patch independently
        └──────────┬──────────┘
                   ↓
        ┌─────────────────────┐
        │  Add residual       │ ← Skip connection
        └──────────┬──────────┘
                   ↓
        Output patches (refined)

    PRE-NORM vs POST-NORM:

    Old approach (Post-Norm):
        output = LayerNorm(input + Attention(input))

    New approach (Pre-Norm, what we use):
        output = input + Attention(LayerNorm(input))

    WHY PRE-NORM?
    - More stable training (gradients flow better)
    - Can train deeper models without special tricks
    - The normalization happens BEFORE the transformation
    - Residual path is "clean" (no normalization in the way)

    RESIDUAL CONNECTIONS - WHY?

    PROBLEM: Deep networks suffer from vanishing gradients
    - Layer 12 output → Layer 11 → ... → Layer 1
    - Gradient gets multiplied at each layer
    - By layer 1, gradient is tiny (vanishes)
    - Early layers don't learn!

    SOLUTION: Add input directly to output
    - output = input + Transformation(input)
    - Gradient flows through both paths:
      * Through transformation (learned path)
      * Through residual (direct path)
    - Even if transformation gradient vanishes, residual path saves us!

    ANALOGY:
    Without residual: Like a game of telephone with 12 people
        - Message gets distorted at each step
        - By the end, completely garbled

    With residual: Like telephone but you can also hear the original
        - Even if relay distorts, you have the source
        - Can combine both for best understanding

    WHAT HAPPENS IN ONE LAYER:

    Input: [Batch=4, Patches=196, Dims=768]
        ↓ Save as residual_1
        ↓ Normalize (stabilize values)
        ↓ Attention (patches interact, gather context)
        ↓ Add residual_1 (preserve original + add learned changes)
        ↓ Save as residual_2
        ↓ Normalize (stabilize values)
        ↓ MLP (each patch "thinks" independently)
        ↓ Add residual_2 (preserve + add learned changes)
    Output: [Batch=4, Patches=196, Dims=768]

    Each layer progressively refines the patch representations!
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize one encoder layer.

        Args:
            config: Vision configuration with all hyperparameters

        Creates:
            1. Self-attention module (for patch interaction)
            2. MLP module (for independent patch processing)
            3. Two LayerNorm modules (for stabilization)
        """
        super().__init__(*args, **kwargs)

        self.embed_dim = config.hidden_size  # 768

        # Self-attention mechanism
        # Allows patches to gather information from each other
        # "Self" means patches attend to patches in same image
        # (as opposed to "cross-attention" where two sequences interact)
        self.self_attn = SiglipAttention(config)

        # First LayerNorm: Applied before attention
        #
        # LayerNorm normalizes across the feature dimension
        # For each patch independently:
        #   normalized = (patch - mean) / sqrt(variance + eps)
        #
        # eps (epsilon) = 1e-6: Small constant for numerical stability
        # Prevents division by zero when variance is very small
        #
        # EXAMPLE:
        # Input patch: [10, 20, 30, 15, 25] (mean=20, var=50)
        # Normalized: [-1.41, 0, 1.41, -0.71, 0.71] (mean=0, var=1)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

        # MLP (Feed-Forward Network)
        # Processes each patch independently
        # No interaction between patches (that's what attention does)
        #
        # Structure: Linear → GELU → Linear
        # 768 → 3072 → 768
        self.mlp = SiglipMLP(config)

        # Second LayerNorm: Applied before MLP
        # Same structure as layer_norm1
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Process patches through one encoder layer.

        Args:
            hidden_states: Patch embeddings
                          Shape: [Batch, Num_Patches, Embed_Dim]
                          EXAMPLE: [4, 196, 768]

        Returns:
            Refined patch embeddings (same shape as input)
            Shape: [Batch, Num_Patches, Embed_Dim]
            EXAMPLE: [4, 196, 768]

        COMPLETE WALKTHROUGH WITH EXAMPLE:

        Input: 196 patches, each a 768-dim vector

        Example patch 50 (middle of image):
            [0.5, -0.3, 0.8, 0.1, ..., 0.2]

        After attention:
            - Gathers info from nearby patches (context)
            - Might now "know" it's part of a cat's face
            [0.6, -0.2, 0.9, 0.15, ..., 0.25]

        After MLP:
            - Processes this contextual information
            - Refines understanding
            [0.65, -0.25, 0.85, 0.12, ..., 0.23]

        Each layer adds progressively richer understanding!
        """

        # ====================================================================
        # BLOCK 1: SELF-ATTENTION WITH RESIDUAL CONNECTION
        # ====================================================================

        # Save the input for later (residual connection)
        #
        # This is the original, unmodified input
        # We'll add it back later to preserve information
        #
        # Shape: [B, 196, 768]
        #
        # ANALOGY:
        # Like making a photocopy before editing a document
        # If edits go wrong, you still have the original
        residual = hidden_states

        # Normalize before attention (Pre-Norm architecture)
        #
        # Input: [B, 196, 768]
        # Output: [B, 196, 768] (same shape, but normalized)
        #
        # For each patch, compute:
        #   mean = average of 768 values
        #   variance = variance of 768 values
        #   normalized_patch = (patch - mean) / sqrt(variance + 1e-6)
        #
        # EXAMPLE FOR ONE PATCH:
        # Before: [5.2, -3.1, 8.7, 2.4, ..., 4.5]
        #         Mean: 3.2, Std: 4.1
        # After:  [0.49, -1.54, 1.34, -0.20, ..., 0.32]
        #         Mean: 0.0, Std: 1.0
        #
        # WHY NORMALIZE?
        # - Prevents values from exploding/vanishing
        # - Keeps gradients in a healthy range
        # - Makes training more stable
        # - Each layer gets input in predictable range
        hidden_states = self.layer_norm1(hidden_states)

        # Apply multi-head self-attention
        #
        # Input: [B, 196, 768] (normalized patches)
        # Output: [B, 196, 768] (contextualized patches)
        #
        # WHAT HAPPENS:
        # Each patch gathers information from other patches
        #
        # EXAMPLE:
        # Patch 50 (cat's eye):
        #   - Attends strongly to patches 49, 51, 64, 36 (nearby patches)
        #   - Attends weakly to patches 0, 195 (far away)
        #   - Gathers color, texture from relevant patches
        #   - Now "knows" it's part of a cat's face
        #
        # We ignore the second return value (attention weights)
        # It contains the attention probabilities [B, 12, 196, 196]
        # Useful for visualization, but not needed for forward pass
        hidden_states, _ = self.self_attn(hidden_states=hidden_states)

        # Add the residual (skip connection)
        #
        # residual: [B, 196, 768] (original input)
        # hidden_states: [B, 196, 768] (attention output)
        # Result: [B, 196, 768] (sum)
        #
        # FORMULA:
        # output = input + Attention(Normalize(input))
        #
        # WHY ADD?
        # 1. GRADIENT FLOW:
        #    Gradients can flow through two paths:
        #    - Through attention (learned path)
        #    - Through residual (direct path)
        #    Even if attention gradients vanish, residual saves us!
        #
        # 2. IDENTITY MAPPING:
        #    If attention learns nothing useful, it can output zeros
        #    Result: output = input (identity function)
        #    Model can decide "this layer isn't needed"
        #
        # 3. INCREMENTAL LEARNING:
        #    Attention learns small refinements to input
        #    Not forced to reconstruct everything from scratch
        #
        # EXAMPLE:
        # residual (original): [0.5, -0.3, 0.8, 0.1, ..., 0.2]
        # attention output: [0.1, 0.05, 0.1, 0.05, ..., 0.03]
        # Sum: [0.6, -0.25, 0.9, 0.15, ..., 0.23]
        #
        # Attention made small adjustments, didn't replace entirely!
        hidden_states = hidden_states + residual

        # ====================================================================
        # BLOCK 2: FEED-FORWARD NETWORK WITH RESIDUAL CONNECTION
        # ====================================================================

        # Save the current state as new residual
        #
        # This is the output from attention block
        # We'll add it back after the MLP
        #
        # Shape: [B, 196, 768]
        residual = hidden_states

        # Normalize before MLP (Pre-Norm architecture)
        #
        # Input: [B, 196, 768]
        # Output: [B, 196, 768] (normalized)
        #
        # Same process as before:
        # For each patch: (patch - mean) / sqrt(variance + eps)
        #
        # EXAMPLE:
        # Before: [0.6, -0.25, 0.9, 0.15, ..., 0.23]
        #         Mean: 0.24, Std: 0.38
        # After:  [0.95, -1.29, 1.74, -0.24, ..., -0.03]
        #         Mean: 0.0, Std: 1.0
        hidden_states = self.layer_norm2(hidden_states)

        # Apply MLP (Feed-Forward Network)
        #
        # Input: [B, 196, 768]
        # Output: [B, 196, 768]
        #
        # WHAT HAPPENS:
        # Each patch is processed independently (no cross-patch interaction)
        #
        # Process for each patch:
        #   1. Expand: 768 → 3072 (gives more capacity)
        #   2. GELU activation (non-linearity)
        #   3. Contract: 3072 → 768 (back to original size)
        #
        # ANALOGY:
        # Attention = Group discussion (patches talk to each other)
        # MLP = Individual thinking (each patch processes alone)
        #
        # EXAMPLE FOR ONE PATCH:
        # Input: [0.95, -1.29, 1.74, -0.24, ..., -0.03] (768 dims)
        # After expand: [0.5, -0.2, 0.8, ..., 0.1] (3072 dims)
        # After GELU: [0.35, -0.09, 0.76, ..., 0.05] (3072 dims)
        # After contract: [0.05, -0.03, 0.05, 0.02, ..., 0.01] (768 dims)
        hidden_states = self.mlp(hidden_states)

        # Add the second residual connection
        #
        # residual: [B, 196, 768] (input to MLP block)
        # hidden_states: [B, 196, 768] (MLP output)
        # Result: [B, 196, 768] (sum)
        #
        # COMPLETE FORMULA FOR THIS LAYER:
        # x1 = x0 + Attention(Norm(x0))        ← Attention block
        # x2 = x1 + MLP(Norm(x1))              ← MLP block
        #
        # EXAMPLE:
        # residual (after attention): [0.6, -0.25, 0.9, 0.15, ..., 0.23]
        # MLP output: [0.05, -0.03, 0.05, 0.02, ..., 0.01]
        # Final: [0.65, -0.28, 0.95, 0.17, ..., 0.24]
        #
        # Again, small refinements, not complete replacement!
        hidden_states = hidden_states + residual

        # Return the refined patch embeddings
        #
        # Shape: [B, 196, 768] (unchanged)
        #
        # But the content has been enriched:
        # - Attention added contextual information
        # - MLP processed that information
        # - Residuals preserved original information
        #
        # This output becomes input to the next encoder layer
        # (or final output if this is the last layer)
        return hidden_states


# ============================================================================
# ENCODER: STACK OF ENCODER LAYERS
# ============================================================================


class SiglipEncoder(nn.Module):
    """
    Stack of transformer encoder layers.

    This stacks multiple encoder layers (e.g., 12) to progressively
    refine the patch representations.

    PROGRESSIVE REFINEMENT:

    Layer 1: Basic patterns
        - Simple edges and colors
        - "This patch is blue"
        - "This patch has a vertical edge"

    Layer 2-3: Local features
        - Simple textures
        - "This patch is fur-like"
        - "This patch is smooth"

    Layer 4-6: Object parts
        - Recognizable components
        - "This is an eye"
        - "This is an ear"

    Layer 7-9: Objects
        - Whole objects
        - "This is a cat's face"
        - "This is a mat"

    Layer 10-12: Scene understanding
        - Relationships and context
        - "Cat is sitting on mat"
        - "Indoor scene"

    ANALOGY:
    Like looking at a pointillist painting:
    - Up close: Just colored dots (early layers)
    - Step back: Forms and shapes emerge (middle layers)
    - Further back: Complete scene visible (late layers)

    Each layer adds a level of abstraction!
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize the encoder.

        Args:
            config: Vision configuration

        Creates:
            A list of encoder layers (e.g., 12 layers)
            Each layer is independent but shares same architecture
        """
        super().__init__(*args, **kwargs)

        self.config = config

        # Create a list of encoder layers
        #
        # nn.ModuleList: Special PyTorch list that:
        # - Registers each layer as a submodule
        # - Enables parameter tracking
        # - Moves all layers to GPU when model.to('cuda')
        #
        # List comprehension creates num_hidden_layers layers
        #
        # EXAMPLE with num_hidden_layers=12:
        # self.layers = [
        #     SiglipEncoderLayer(config),  # Layer 0
        #     SiglipEncoderLayer(config),  # Layer 1
        #     SiglipEncoderLayer(config),  # Layer 2
        #     ...
        #     SiglipEncoderLayer(config),  # Layer 11
        # ]
        #
        # Each layer has same architecture but different learned parameters
        # They're independent but work together in sequence
        #
        # PARAMETER COUNT:
        # One layer ≈ 7M parameters (attention + MLP + norms)
        # 12 layers ≈ 84M parameters total
        self.layers = nn.ModuleList(
            [SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        """
        Process patches through all encoder layers sequentially.

        Args:
            input_embeds: Initial patch embeddings with positions
                         Shape: [Batch, Num_Patches, Embed_Dim]
                         EXAMPLE: [4, 196, 768]

        Returns:
            Final contextualized embeddings
            Shape: [Batch, Num_Patches, Embed_Dim]
            EXAMPLE: [4, 196, 768]

        COMPLETE TRANSFORMATION:

        Input embeddings (layer 0):
            Patch 50: [0.5, -0.3, 0.8, ..., 0.2]
            Simple patch features

        After layer 1:
            Patch 50: [0.52, -0.28, 0.82, ..., 0.21]
            Basic patterns detected

        After layer 3:
            Patch 50: [0.58, -0.22, 0.88, ..., 0.25]
            Local textures recognized

        After layer 6:
            Patch 50: [0.65, -0.15, 0.95, ..., 0.30]
            Object parts identified

        After layer 9:
            Patch 50: [0.72, -0.08, 1.02, ..., 0.35]
            Complete objects understood

        After layer 12 (final):
            Patch 50: [0.78, -0.02, 1.08, ..., 0.40]
            Full scene context integrated

        Each layer refines and enriches the representation!
        """

        # Start with input embeddings
        # These come from the embedding layer:
        # - Patch embeddings (from Conv2d)
        # - Position embeddings (learned)
        #
        # Shape: [B, 196, 768]
        hidden_states = input_embeds

        # Pass through each encoder layer sequentially
        #
        # SEQUENTIAL PROCESSING:
        # Layer 0: input → output_0
        # Layer 1: output_0 → output_1
        # Layer 2: output_1 → output_2
        # ...
        # Layer 11: output_10 → output_11 (final)
        #
        # Each layer:
        # 1. Normalizes input
        # 2. Applies attention (patches interact)
        # 3. Adds residual
        # 4. Normalizes again
        # 5. Applies MLP (patches process independently)
        # 6. Adds residual
        #
        # PROGRESSIVE REFINEMENT:
        # Early layers: Learn basic features (edges, colors)
        # Middle layers: Learn object parts (eyes, ears)
        # Late layers: Learn scene context (cat on mat)
        #
        # GRADIENT FLOW:
        # Thanks to residual connections, gradients flow easily
        # Even layer 11 → layer 0 gradient path is clear
        #
        # EXAMPLE TRACE FOR ONE PATCH:
        # Input: Basic patch features
        # Layer 1: + edge detection
        # Layer 2: + texture recognition
        # Layer 3: + local patterns
        # Layer 4: + part detection
        # Layer 5: + part relationships
        # Layer 6: + object recognition
        # Layer 7: + object details
        # Layer 8: + spatial relationships
        # Layer 9: + scene understanding
        # Layer 10: + context integration
        # Layer 11: + high-level reasoning
        # Layer 12: + final refinement
        # Output: Rich, contextualized representation
        for encoder_layer in self.layers:
            # Each iteration processes all patches through one layer
            # Input shape: [B, 196, 768]
            # Output shape: [B, 196, 768] (unchanged)
            hidden_states = encoder_layer(hidden_states)

        # Return the final hidden states
        #
        # Shape: [B, 196, 768]
        #
        # These are now rich, contextualized patch embeddings
        # Each patch "knows":
        # - What it contains visually
        # - Where it is in the image
        # - How it relates to other patches
        # - What role it plays in the overall scene
        #
        # Ready for final normalization and projection!
        return hidden_states


# ============================================================================
# VISION TRANSFORMER: COMPLETE PIPELINE
# ============================================================================


class SiglipVisionTransformer(nn.Module):
    """
    Complete Vision Transformer pipeline.

    Combines all components into full image processing system:
    1. Embeddings: Image → Patches with positions
    2. Encoder: Progressive refinement through layers
    3. Final norm: Stabilize output

    COMPLETE PIPELINE:

    Raw image [3, 224, 224]
        ↓ Patch embedding (Conv2d)
        ↓ Position embedding (learned)
    Patch embeddings [196, 768]
        ↓ Encoder layer 1
        ↓ Encoder layer 2
        ↓ ...
        ↓ Encoder layer 12
    Contextualized embeddings [196, 768]
        ↓ Final LayerNorm
    Final output [196, 768]

    WHAT EACH PATCH LEARNS:

    Input: Raw pixel values
        "RGB values in 16×16 grid"

    After embedding:
        "Blue patch with vertical edge at top-left"

    After early layers (1-3):
        "Furry texture, blue-ish color"

    After middle layers (4-6):
        "Part of an eye, with pupil and iris"

    After late layers (7-12):
        "Cat's left eye, cat is sitting, indoor scene"

    Progressive abstraction from pixels to semantics!
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize the vision transformer.

        Args:
            config: Vision configuration

        Creates:
            1. Embedding layer (patches + positions)
            2. Encoder (stack of transformer layers)
            3. Final LayerNorm
        """
        super().__init__(*args, **kwargs)

        self.config = config
        self.embed_dim = config.hidden_size  # 768

        # Patch embedding layer
        #
        # Converts image to sequence of patch embeddings
        # - Conv2d to extract patches
        # - Learned position embeddings
        #
        # Input: [B, 3, 224, 224]
        # Output: [B, 196, 768]
        self.embeddings = SiglipVisionEmbeddings(config)

        # Stack of transformer encoder layers
        #
        # Progressively refines patch representations
        # - Multiple attention and MLP layers
        # - Residual connections throughout
        #
        # Input: [B, 196, 768]
        # Output: [B, 196, 768] (refined)
        self.encoder = SiglipEncoder(config)

        # Final layer normalization
        #
        # Applied after all encoder layers
        # Ensures output has stable magnitudes
        #
        # WHY FINAL NORM?
        # - After 12 layers, values might have drifted
        # - Normalization brings them to consistent range
        # - Makes downstream processing more stable
        # - Standard practice in transformers
        #
        # Input: [B, 196, 768]
        # Output: [B, 196, 768] (normalized)
        self.post_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Process images through complete vision transformer.

        Args:
            pixel_values: Preprocessed images
                         Shape: [Batch, Channels, Height, Width]
                         EXAMPLE: [4, 3, 224, 224]
                         Values: Normalized to [-1, 1]

        Returns:
            Final patch embeddings
            Shape: [Batch, Num_Patches, Embed_Dim]
            EXAMPLE: [4, 196, 768]

        COMPLETE EXAMPLE TRACE:

        Input: Photo of a cat on a mat
            [4, 3, 224, 224] RGB pixels

        STEP 1: Embedding
        └→ Divide into 14×14 = 196 patches
        └→ Each patch becomes 768-dim vector
        └→ Add position information
        └→ Output: [4, 196, 768]

        STEP 2: Encoder (12 layers)
        Layer 1: Detect basic patterns
        └→ Edges, colors, simple textures

        Layer 2-3: Recognize local features
        └→ Fur texture, smooth surfaces

        Layer 4-6: Identify object parts
        └→ Eyes, ears, paws, mat corners

        Layer 7-9: Understand objects
        └→ Cat face, cat body, mat surface

        Layer 10-12: Integrate scene context
        └→ Cat sitting on mat, indoor setting
        └→ Output: [4, 196, 768]

        STEP 3: Final normalization
        └→ Stabilize output values
        └→ Output: [4, 196, 768]

        Result: 196 rich, contextualized patch embeddings
        Each patch understands both local content and global context!
        """

        # ====================================================================
        # STEP 1: CONVERT IMAGE TO PATCH EMBEDDINGS
        # ====================================================================

        # Input: [B, 3, 224, 224] (RGB images)
        # Output: [B, 196, 768] (patch embeddings with positions)
        #
        # What happens inside:
        # 1. Conv2d extracts 16×16 patches → [B, 768, 14, 14]
        # 2. Flatten to sequence → [B, 768, 196]
        # 3. Transpose → [B, 196, 768]
        # 4. Add position embeddings → [B, 196, 768]
        #
        # EXAMPLE:
        # Image: Cat photo (224×224 pixels)
        # Patch 0 (top-left 16×16): Sky/background
        #   Embedding: [0.1, -0.2, 0.3, ..., 0.4] (768 dims)
        # Patch 50 (cat's eye):
        #   Embedding: [0.5, -0.3, 0.8, ..., 0.2] (768 dims)
        # Patch 195 (bottom-right): Mat corner
        #   Embedding: [0.2, 0.1, -0.1, ..., 0.3] (768 dims)
        hidden_state = self.embeddings(pixel_values)

        # ====================================================================
        # STEP 2: PROCESS THROUGH TRANSFORMER ENCODER
        # ====================================================================

        # Input: [B, 196, 768] (initial patch embeddings)
        # Output: [B, 196, 768] (contextualized embeddings)
        #
        # What happens inside:
        # - 12 encoder layers process sequentially
        # - Each layer: LayerNorm → Attention → Residual → LayerNorm → MLP → Residual
        # - Patches progressively gather context from each other
        # - Early layers: Basic features
        # - Middle layers: Object parts
        # - Late layers: Scene understanding
        #
        # TRANSFORMATION EXAMPLE FOR PATCH 50 (cat's eye):
        # Input: [0.5, -0.3, 0.8, 0.1, ..., 0.2]
        #   "Blue patch with round shape"
        #
        # After layer 3: [0.52, -0.28, 0.85, 0.12, ..., 0.22]
        #   "Blue patch, smooth texture, round"
        #
        # After layer 6: [0.58, -0.22, 0.92, 0.15, ..., 0.26]
        #   "Eye-like shape, pupil visible"
        #
        # After layer 9: [0.65, -0.15, 1.0, 0.18, ..., 0.31]
        #   "Cat's left eye, cat face visible"
        #
        # After layer 12: [0.72, -0.08, 1.08, 0.22, ..., 0.36]
        #   "Cat's eye, cat sitting on mat, indoor scene"
        #
        # Each patch now understands its role in the bigger picture!
        last_hidden_state = self.encoder(input_embeds=hidden_state)

        # ====================================================================
        # STEP 3: FINAL LAYER NORMALIZATION
        # ====================================================================

        # Input: [B, 196, 768] (encoder output)
        # Output: [B, 196, 768] (normalized)
        #
        # WHY FINAL NORM?
        # After 12 layers of transformations, values might be large/small
        # Normalization ensures consistent range for downstream use
        #
        # For each patch:
        #   normalized = (patch - mean) / sqrt(variance + eps)
        #
        # EXAMPLE FOR ONE PATCH:
        # Before: [0.72, -0.08, 1.08, 0.22, ..., 0.36]
        #         Mean: 0.32, Std: 0.41
        # After:  [0.98, -0.98, 1.85, -0.24, ..., 0.10]
        #         Mean: 0.0, Std: 1.0
        #
        # This ensures all patches have similar magnitude
        # Makes it easier for the multimodal projector to process
        last_hidden_state = self.post_layernorm(last_hidden_state)

        # Return the final contextualized patch embeddings
        #
        # Shape: [B, 196, 768]
        #
        # These embeddings are now ready to be:
        # 1. Projected to language space (PaliGemma's projector)
        # 2. Merged with text embeddings
        # 3. Processed by the language model
        #
        # Each of the 196 vectors contains:
        # - Visual information about that patch
        # - Spatial information (position in image)
        # - Contextual information (relationship to other patches)
        # - Semantic information (what objects/scenes are present)
        #
        # From pixels to meaning in one forward pass!
        return last_hidden_state


# ============================================================================
# VISION MODEL: TOP-LEVEL WRAPPER
# ============================================================================


class SiglipVisionModel(nn.Module):
    """
    Top-level wrapper for the SigLIP vision model.

    This is the main class you instantiate to use the vision encoder.
    It wraps the vision transformer and provides a clean interface.

    WHY A WRAPPER?

    - Consistent interface with other models
    - Easy to add additional functionality later
    - Matches HuggingFace's model structure
    - Can add hooks, logging, etc. without modifying core

    USAGE:

    ```
    # Create configuration
    config = SiglipVisionConfig(
        hidden_size=768,
        num_hidden_layers=12,
        image_size=224,
        patch_size=16
    )

    # Initialize model
    model = SiglipVisionModel(config)

    # Process images
    images = torch.randn(4, 3, 224, 224)  # Batch of 4 images
    embeddings = model(images)  #
    ```

    WHAT YOU GET:

    Input: Batch of RGB images
    Output: Batch of patch embeddings

    Each image → 196 patches → 196 vectors of 768 dimensions
    Each vector captures rich visual and semantic information
    """

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        """
        Initialize the vision model.

        Args:
            config: Vision configuration

        Creates:
            The complete vision transformer pipeline
        """
        super().__init__(*args, **kwargs)

        self.config = config

        # Create the vision transformer
        # This contains:
        # - Embedding layer (patches + positions)
        # - Encoder (12 transformer layers)
        # - Final normalization
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Process images through the vision model.

        Args:
            pixel_values: Preprocessed images
                         Shape: [Batch, Channels, Height, Width]
                         EXAMPLE: [4, 3, 224, 224]
                         Must be normalized (mean=0, std=1)

        Returns:
            Patch embeddings
            Shape: [Batch, Num_Patches, Embed_Dim]
            EXAMPLE: [4, 196, 768]

        COMPLETE TRANSFORMATION PIPELINE:

        Input: Raw images (preprocessed)
        ├─ Shape: [4, 3, 224, 224]
        ├─ Type: Float tensor
        └─ Values: [-1, 1] (normalized)

        ↓ Vision Transformer

        1. Patch Embedding
           ├─ Conv2d: Extract 16×16 patches
           ├─ Result: 14×14 = 196 patches per image
           └─ Add positions: Each patch knows its location

        2. Transformer Encoder (12 layers)
           ├─ Layer 1-3: Basic visual patterns
           ├─ Layer 4-6: Object parts
           ├─ Layer 7-9: Complete objects
           └─ Layer 10-12: Scene context

        3. Final Normalization
           └─ Stabilize output values

        ↓

        Output: Contextualized embeddings
        ├─ Shape: [4, 196, 768]
        ├─ Type: Float tensor
        └─ Content: Rich visual and semantic features

        WHAT THE OUTPUT REPRESENTS:

        For a photo of "cat sitting on mat":

        Patch 0 (background):
            [0.1, -0.2, 0.3, ..., 0.4]
            "Background wall, neutral color, indoor"

        Patch 50 (cat's face):
            [0.5, -0.3, 0.8, ..., 0.2]
            "Cat face, whiskers, eyes visible, sitting posture"

        Patch 100 (cat's body):
            [0.3, 0.1, -0.2, ..., 0.5]
            "Cat body, fur texture, sitting position"

        Patch 150 (mat):
            [0.2, 0.4, -0.1, ..., 0.3]
            "Textile mat, under cat, indoor floor"

        Each patch embedding encodes both local content and global context!

        NEXT STEPS (in PaliGemma):

        These embeddings will be:
        1. Projected to language space (2048-dim)
        2. Merged with text embeddings
        3. Processed by Gemma language model
        4. Used to generate text responses

        The vision model has done its job: convert pixels to meaning!
        """

        # Pass through the vision transformer
        #
        # pixel_values: [Batch, 3, 224, 224]
        # ↓ Embeddings: Image → Patches with positions
        # ↓ Encoder: 12 layers of attention + MLP
        # ↓ Final norm: Stabilize output
        # output: [Batch, 196, 768]
        #
        # The vision_model.forward() handles:
        # 1. self.embeddings(pixel_values)
        # 2. self.encoder(embeddings)
        # 3. self.post_layernorm(encoder_output)
        #
        # We just call it and return the result!
        return self.vision_model(pixel_values=pixel_values)


# ============================================================================
# SUMMARY: COMPLETE SIGLIP VISION ENCODER
# ============================================================================
"""
CONGRATULATIONS! You now understand the complete SigLIP vision encoder!

ARCHITECTURE RECAP:

1. SiglipVisionConfig
   └─ Stores all hyperparameters (sizes, layers, etc.)

2. SiglipVisionEmbeddings
   ├─ Conv2d: Extracts image patches
   └─ Learned positions: Adds spatial information

3. SiglipAttention
   ├─ Multi-head mechanism: Different perspectives
   ├─ Query/Key/Value: Matching and retrieval
   └─ Scaled dot-product: Stable attention scores

4. SiglipMLP
   ├─ Expansion: 768 → 3072 (more capacity)
   ├─ GELU: Smooth non-linearity
   └─ Contraction: 3072 → 768 (distill information)

5. SiglipEncoderLayer
   ├─ Pre-LayerNorm: Normalize before transformation
   ├─ Attention block: Patches interact
   ├─ Residual: Preserve information
   ├─ MLP block: Independent processing
   └─ Residual: Preserve again

6. SiglipEncoder
   └─ Stacks 12 encoder layers
      ├─ Progressive refinement
      └─ Pixels → Semantics

7. SiglipVisionTransformer
   ├─ Embeddings: Image → Patches
   ├─ Encoder: Refine representations
   └─ Final norm: Stabilize output

8. SiglipVisionModel
   └─ Top-level wrapper for clean interface

KEY CONCEPTS LEARNED:

✓ Patch-based processing (reduces computation)
✓ Learned positional embeddings (spatial awareness)
✓ Multi-head attention (multiple perspectives)
✓ Feed-forward networks (independent processing)
✓ Residual connections (gradient flow)
✓ Layer normalization (training stability)
✓ Pre-norm architecture (better than post-norm)
✓ Progressive abstraction (pixels → semantics)

WHAT MAKES SIGLIP SPECIAL:

1. No CLS token (unlike ViT)
   - All patches are equal
   - More flexible for downstream tasks

2. Sigmoid loss training
   - Better for contrastive learning
   - Efficient scaling

3. Optimized for multimodal use
   - Designed to work with language models
   - Clean patch embeddings

WHAT HAPPENS TO THE OUTPUT:

SigLIP output: [Batch, 196, 768]
   ↓
PaliGemma Projector: [Batch, 196, 2048]
   ↓
Merge with text: [Batch, 256+text_len, 2048]
   ↓
Gemma Language Model: Process and generate
   ↓
Output: Text response!

The vision encoder is the "eyes" of PaliGemma!
It sees the image and converts it to a format the language model can understand.

"""
