import math

import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    """
    WHAT IT DOES:
    Converts word IDs (integers like 5, 12, 8) into vectors (lists of numbers).

    WHY WE NEED IT:
    Neural networks can't process words directly. They need numbers.
    So "cat" becomes [0.2, -0.5, 0.8, 0.1, ...] - a list of 512 numbers.
    Each word gets its own unique list of numbers.

    ANALOGY:
    Think of it like a phone book. You look up a name (word ID) and get
    a phone number (vector). Except instead of one phone number, you get
    a whole list of 512 numbers that represent that word.
    """

    def __init__(self, d_model: int, vocab_size: int, *args, **kwargs) -> None:
        """
        SETTING UP THE LAYER:

        d_model: How many numbers represent each word. Usually 512.
                 Bigger = more information but slower.

        vocab_size: How many unique words we know. Usually 30,000-50,000.
                    This is the size of our "phone book".
        """

        super().__init__(*args, **kwargs)

        self.d_model = d_model
        self.vocab_size = vocab_size

        # Create the actual lookup table.
        # This is a matrix with vocab_size rows and d_model columns.
        # Each row is the vector for one word.
        # The model will learn what numbers to put in this table during training.
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

    def forward(self, x):
        """
        INPUT: x is a tensor of word IDs, like [5, 12, 8, 23]

        STEP 1: Look up the vector for each word ID in our table
        STEP 2: Multiply all the numbers by sqrt(d_model)

        OUTPUT: A tensor where each word ID is replaced by its vector

        WHY MULTIPLY BY SQRT(d_model)?
        The original Transformer paper found this helps training.
        It makes the embedding vectors have a similar scale to the
        positional encodings we'll add later. Without this scaling,
        the positional information would be too weak compared to the
        word information.
        """
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    WHAT IT DOES:
    Adds position information to word vectors so the model knows
    the ORDER of words in a sentence.

    WHY WE NEED IT:
    Transformers look at all words at the same time. Without position info,
    "dog bites man" would look identical to "man bites dog".
    We need to tell the model which word came first, second, third, etc.

    HOW IT WORKS:
    We create a unique pattern of numbers for each position using
    sine and cosine waves. Position 0 gets one pattern, position 1
    gets a different pattern, position 2 another pattern, and so on.
    These patterns are added to the word vectors.

    THE MATH:
    For position p and dimension i, we use:
    - Even dimensions (0,2,4...): sin(p / 10000^(2i/d_model))
    - Odd dimensions (1,3,5...): cos(p / 10000^(2i/d_model))

    This creates wave patterns that vary smoothly with position.
    """

    def __init__(
        self, d_model: int, seq_len: int, dropout: float, *args, **kwargs
    ) -> None:
        """
        SETTING UP THE LAYER:

        d_model: Size of embedding vectors. Must match InputEmbedding.
                 Usually 512.

        seq_len: Maximum sentence length we'll handle. Usually 512 or 1024.
                 If a sentence is longer than this, it gets cut off.

        dropout: A number between 0 and 1 (like 0.1 = 10%).
                 During training, randomly sets that percentage of numbers to zero.
                 This is a regularization technique that prevents overfitting.
                 Makes the model more robust by forcing it not to rely on
                 any single number too much.
        """
        super().__init__(*args, **kwargs)

        # Store the parameters
        self.d_model = d_model
        self.seq_len = seq_len

        # Create dropout layer
        self.dropout = nn.Dropout(dropout)

        # Create an empty matrix to store positional encodings.
        # We'll have one row for each position (0, 1, 2, ... seq_len-1)
        # and d_model columns (to match the embedding size).
        pe = torch.zeros(seq_len, d_model)

        # Create a column vector of position numbers: 0, 1, 2, 3, ...
        # arange creates [0, 1, 2, 3, 4, ...]
        # unsqueeze(1) reshapes it from [0, 1, 2, 3] into [[0], [1], [2], [3]]
        # We need this column shape for the matrix math that comes next.
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        # Calculate the division term for the sine/cosine formula.
        # This creates different frequencies for different dimensions.
        #
        # BREAKDOWN:
        # - arange(0, d_model, 2) creates [0, 2, 4, 6, 8, ...]
        # - We multiply by -log(10000) / d_model
        # - exp() converts back from log space
        #
        # RESULT: [1, 1/10000^(2/d_model), 1/10000^(4/d_model), ...]
        #
        # This creates different wave frequencies. Some dimensions will have
        # fast-changing waves, others slow-changing waves. This variety helps
        # the model distinguish between different positions.
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Fill the even columns (0, 2, 4, 6, ...) with SINE values.
        #
        # SLICING NOTATION:
        # pe[:, 0::2] means:
        # - : take all rows (all positions)
        # - 0::2 means start at column 0, then take every 2nd column
        #   So columns 0, 2, 4, 6, 8, 10, ...
        pe[:, 0::2] = torch.sin(position * div_term)

        # Fill the odd columns (1, 3, 5, 7, ...) with COSINE values.
        #
        # pe[:, 1::2] means:
        # - : take all rows (all positions)
        # - 1::2 means start at column 1, then take every 2nd column
        #   So columns 1, 3, 5, 7, 9, 11, ...
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add a batch dimension to the front.
        # Changes shape from (seq_len, d_model) to (1, seq_len, d_model).
        # The 1 at the front means it can broadcast to any batch size.
        # So it works whether you're processing 1 sentence or 100 sentences at once.
        pe = pe.unsqueeze(0)

        # Register this as a buffer.
        #
        # WHAT'S A BUFFER?
        # It's a tensor that's part of the model but NOT trainable.
        #
        # WHAT DOES register_buffer DO?
        # - Saves it when you save the model
        # - Moves it to GPU when you move the model to GPU
        # - Does NOT update it during training (no gradients)
        #
        # WHY USE A BUFFER HERE?
        # Positional encodings are fixed mathematical patterns.
        # They don't need to be learned. We just calculate them once
        # and reuse them. So buffer is perfect - it's permanent but not trainable.
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        WHAT HAPPENS WHEN YOU USE THIS LAYER:

        INPUT: x is word embeddings from InputEmbedding
               Shape: (batch_size, seq_len, d_model)
               Example: (32, 50, 512) means 32 sentences, each 50 words,
                        each word is a 512-number vector

        STEP 1: Get the positional encodings for this sequence length
        STEP 2: Add them to the word embeddings
        STEP 3: Apply dropout (only during training)

        OUTPUT: Word embeddings with position info
                Same shape as input: (batch_size, seq_len, d_model)

        NOW EACH WORD VECTOR CONTAINS:
        - Its original semantic meaning (from InputEmbedding)
        - Its position in the sentence (from PositionalEncoding)
        """
        # Extract the positional encodings we need.
        #
        # self.pe has all encodings up to max length (seq_len).
        # But our input might be shorter. If sentence is 50 words,
        # we only need the first 50 positional encodings.
        #
        # INDEXING BREAKDOWN:
        # self.pe[:, :x.shape[1], :]
        # - First : means take the batch dimension (the 1)
        # - :x.shape[1] means take positions 0 to x.shape[1]-1
        #   (if input has 50 words, take first 50 encodings)
        # - Last : means take all d_model dimensions
        #
        # requires_grad_(False) tells PyTorch:
        # "Don't calculate gradients for this. It's not trainable."
        # The underscore means it modifies the tensor in-place.
        x = x + self.pe[:, : x.shape[1], :].requires_grad_(False)  # type: ignore

        # Apply dropout. This randomly zeros out some numbers during training
        # to prevent overfitting. During evaluation (inference), dropout is
        # automatically turned off and this just returns x unchanged.
        return self.dropout(x)


class LayerNormalization(nn.Module):
    """
    WHAT IT DOES:
    Normalizes the values in each layer to have zero mean and unit variance.
    This helps the neural network train faster and more stably.

    WHY WE NEED IT:
    During training, the values flowing through the network can become very large
    or very small. This makes training unstable and slow.
    Layer normalization fixes this by standardizing the values.

    ANALOGY:
    Imagine you're grading test scores from different classes.
    Class A: scores are 10, 20, 30, 40
    Class B: scores are 1000, 2000, 3000, 4000

    These are on completely different scales! Layer normalization converts both
    to a standard scale (like converting to percentiles) so you can compare them.
    It transforms each row to have mean=0 and variance=1.

    THE FORMULA:
    output = gamma * (input - mean) / sqrt(variance + epsilon) + beta

    Where:
    - mean and variance are calculated from the input
    - epsilon prevents division by zero
    - gamma and beta are learnable parameters (the model adjusts these during training)
    """

    def __init__(self, eps: float = 10**-6) -> None:
        """
        SETTING UP THE LAYER:

        eps: A tiny number added to the denominator to prevent division by zero.
             Default is 0.000001 (one millionth).

        WHY DO WE NEED EPSILON?
        If all values in a layer are identical, the standard deviation would be zero.
        Dividing by zero causes errors. Adding epsilon (a tiny number) prevents this.
        It's like adding 0.000001 to make sure you never divide by exactly zero.
        """
        # Required for all PyTorch layers
        super().__init__()

        # Store epsilon for use in normalization
        # This small number prevents numerical instability
        self.eps = eps

        # Create learnable parameter ALPHA (also called gamma or gain)
        # This is the SCALE parameter - it stretches or shrinks the normalized values.
        #
        # nn.Parameter tells PyTorch:
        # "This is a learnable parameter. Update it during training."
        #
        # torch.ones(1) initializes it to 1.0
        # Starting at 1.0 means initially no scaling (multiplication by 1 does nothing).
        # During training, the model will learn the optimal value for alpha.
        self.alpha = nn.Parameter(torch.ones(1))

        # Create learnable parameter BIAS (also called beta or shift)
        # This is the SHIFT parameter - it moves the normalized values up or down.
        #
        # torch.zeros(1) would be more standard here, starting at 0.0
        # Starting at 0.0 means initially no shifting (adding 0 does nothing).
        #
        # NOTE: Your code has torch.ones(1) which starts at 1.0 instead.
        # This is unusual but not wrong - just a different initialization.
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        WHAT HAPPENS WHEN YOU USE THIS LAYER:

        INPUT: x is a tensor of any shape, typically (batch_size, seq_len, d_model)
               Example: (32, 50, 512) means 32 sentences, 50 words each, 512 dimensions

        STEP 1: Calculate mean across the last dimension
        STEP 2: Calculate standard deviation across the last dimension
        STEP 3: Normalize: subtract mean and divide by std
        STEP 4: Scale by alpha and shift by bias

        OUTPUT: Normalized tensor with same shape as input

        WHY NORMALIZE ACROSS THE LAST DIMENSION?
        In transformers, the last dimension is the feature dimension (d_model).
        We normalize each position independently across all its features.
        This means each word vector gets normalized separately.
        """
        # STEP 1: Calculate the mean across the last dimension
        #
        # dim=-1 means the last dimension
        # For shape (32, 50, 512), this calculates mean across the 512 features
        # Result shape: (32, 50, 1)
        #
        # keepdim=True keeps the dimension so we can broadcast during subtraction
        # Without it, shape would be (32, 50) and broadcasting wouldn't work properly
        mean = x.mean(dim=-1, keepdim=True)

        # STEP 2: Calculate the standard deviation across the last dimension
        #
        # std measures how spread out the values are
        # dim=-1 means calculate across the last dimension (the 512 features)
        # keepdim=True preserves the dimension for broadcasting
        #
        # NOTE: By default, PyTorch's std uses unbiased=True (Bessel's correction).
        # For layer normalization, you typically want unbiased=False to match the paper.
        # Consider using: std = x.std(dim=-1, keepdim=True, unbiased=False)
        std = x.std(dim=-1, keepdim=True, unbiased=False)

        # STEP 3 & 4: Normalize, scale, and shift
        #
        # NORMALIZATION (the core operation):
        # (x - mean) / (std + eps)
        # - Subtract mean: centers the data around zero
        # - Divide by std: scales to unit variance
        # - Add eps to std: prevents division by zero
        #
        # SCALE AND SHIFT (learnable transformation):
        # alpha * normalized + bias
        # - Multiply by alpha: allows the model to learn the optimal scale
        # - Add bias: allows the model to learn the optimal shift
        #
        # WHY MAKE ALPHA AND BIAS LEARNABLE?
        # Sometimes perfect normalization (mean=0, std=1) isn't optimal.
        # The model might want to use a different scale or shift.
        # Making these learnable lets the model find the best values.

        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):
    """
    WHAT IT DOES:
    A simple two-layer neural network that processes each position in the sequence
    independently. It expands the dimensionality, applies non-linearity, then
    projects back to the original size.

    WHY WE NEED IT:
    After the attention mechanism gathers information from different positions,
    the feed-forward network processes and refines that information.
    The attention layer decides WHERE to look, the feed-forward network decides
    WHAT TO DO with what it found.

    ARCHITECTURE:
    Input (d_model) -> Linear Layer 1 -> ReLU -> Dropout -> Linear Layer 2 -> Output (d_model)
                         expands to d_ff                      shrinks back

    ANALOGY:
    Think of it like chewing food. Attention is gathering the food (collecting
    information from different places). The feed-forward network is chewing it
    (breaking it down and processing it). You expand your mouth (first linear layer),
    chew with your teeth (ReLU activation), then swallow back down (second linear layer).

    THE PAPER'S FORMULA:
    FFN(x) = max(0, xW1 + b1)W2 + b2

    Where:
    - W1, b1 are weights and biases of first linear layer
    - max(0, ...) is ReLU activation (sets negative values to zero)
    - W2, b2 are weights and biases of second linear layer
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        """
        SETTING UP THE LAYER:

        d_model: Dimension of input and output vectors.
                 This is the standard embedding size used throughout the transformer.
                 Example: 512 (must match the embedding dimension)

        d_ff: Dimension of the inner (hidden) layer.
              This is typically 4 times larger than d_model.
              Example: 2048 when d_model=512

              WHY MAKE IT BIGGER?
              The expansion allows the network to learn more complex transformations.
              It's like having more workspace - you can do more sophisticated processing
              when you have more room to work with. Then we compress back to d_model.

        dropout: Probability of dropping neurons during training (e.g., 0.1 = 10%).
                 Applied after the ReLU activation for regularization.
                 Helps prevent overfitting by randomly ignoring some neurons.
        """
        # Required for all PyTorch layers
        super().__init__()

        # FIRST LINEAR LAYER (expansion layer)
        # Transforms from d_model dimensions to d_ff dimensions (usually 4x larger)
        #
        # This layer has two components:
        # - Weight matrix W1: shape (d_model, d_ff)
        # - Bias vector b1: shape (d_ff)
        #
        # If d_model=512 and d_ff=2048:
        # This layer learns 512 * 2048 = 1,048,576 weights plus 2048 biases
        self.linear_1 = nn.Linear(d_model, d_ff)

        # DROPOUT LAYER
        # During training, randomly sets some values to zero with probability 'dropout'
        # During evaluation, this layer does nothing (just passes values through)
        #
        # PURPOSE:
        # Prevents overfitting by forcing the network not to rely too heavily on
        # any single neuron. Makes the network more robust and generalizable.
        self.dropout = nn.Dropout(dropout)

        # SECOND LINEAR LAYER (projection layer)
        # Transforms from d_ff dimensions back down to d_model dimensions
        #
        # This layer also has:
        # - Weight matrix W2: shape (d_ff, d_model)
        # - Bias vector b2: shape (d_model)
        #
        # If d_ff=2048 and d_model=512:
        # This layer learns 2048 * 512 = 1,048,576 weights plus 512 biases
        #
        # WHY PROJECT BACK TO d_model?
        # So the output matches the input size and can be added via residual connections.
        # The whole transformer stack needs consistent dimensionality.
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        """
        WHAT HAPPENS WHEN YOU USE THIS LAYER:

        INPUT: x is a tensor of shape (batch_size, seq_len, d_model)
               Example: (32, 50, 512) means:
               - 32 sentences
               - 50 words per sentence
               - 512-dimensional representation per word

        STEP 1: First linear transformation (expand)
                Shape: (32, 50, 512) -> (32, 50, 2048)

        STEP 2: ReLU activation
                Sets all negative values to zero
                Shape stays: (32, 50, 2048)

        STEP 3: Dropout
                Randomly zeros out some values (only during training)
                Shape stays: (32, 50, 2048)

        STEP 4: Second linear transformation (project back)
                Shape: (32, 50, 2048) -> (32, 50, 512)

        OUTPUT: Tensor of shape (batch_size, seq_len, d_model)
                Same shape as input, but with refined representations

        IMPORTANT NOTE:
        This processes each position INDEPENDENTLY.
        There's no interaction between different positions in the sequence.
        The same transformation is applied to position 1, position 2, position 3, etc.
        That's why it's called "position-wise" feed-forward.
        """
        # STEP 1: Apply first linear layer (expansion)
        # Input shape: (batch_size, seq_len, d_model)
        # Output shape: (batch_size, seq_len, d_ff)
        expanded = self.linear_1(x)

        # STEP 2: Apply ReLU activation
        # ReLU(z) = max(0, z)
        # This introduces non-linearity into the network
        #
        # WHY NON-LINEARITY?
        # Without it, stacking multiple linear layers would be equivalent to
        # a single linear layer. ReLU allows the network to learn complex patterns.
        #
        # WHAT RELU DOES:
        # If value > 0: keep it
        # If value ≤ 0: set to 0
        activated = torch.relu(expanded)

        # STEP 3: Apply dropout (only active during training)
        # Randomly zeros out dropout_rate percent of the values
        # Example: if dropout=0.1, about 10% of values become zero
        regularized = self.dropout(activated)

        # STEP 4: Apply second linear layer (projection back to d_model)
        # Input shape: (batch_size, seq_len, d_ff)
        # Output shape: (batch_size, seq_len, d_model)
        output = self.linear_2(regularized)

        return output

        # The above can be written in one line:
        # return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))
        # But breaking it into steps makes it clearer what's happening


class MultiHeadAttentionBlock(nn.Module):
    """
    WHAT IT DOES:
    Implements the multi-head attention mechanism - the core innovation of transformers.
    It allows the model to focus on different parts of the input sequence simultaneously
    from multiple "perspectives" (heads).

    WHY WE NEED IT:
    Single attention might miss important relationships. Multiple heads let the model
    attend to different aspects at once. For example:
    - Head 1 might focus on grammar relationships
    - Head 2 might focus on semantic relationships
    - Head 3 might focus on long-range dependencies

    THE BIG PICTURE:
    Input -> Split into h heads -> Each head computes attention independently ->
    Concatenate all heads -> Project back to d_model

    ANALOGY:
    Imagine reading a book with multiple perspectives:
    - One perspective focuses on plot
    - Another focuses on character development
    - Another focuses on writing style
    Each head is like one of these perspectives, looking at the same text differently.

    THE FORMULA FROM THE PAPER:
    MultiHead(Q,K,V) = Concat(head_1, head_2, ..., head_h) * W_O
    where head_i = Attention(Q*W_Q_i, K*W_K_i, V*W_V_i)
    """

    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        """
        SETTING UP THE LAYER:

        d_model: Total dimension of the model (e.g., 512)
                 This is the size of input and output vectors

        h: Number of attention heads (e.g., 8)
           More heads = more perspectives, but each head gets less capacity
           Common values: 8, 12, 16

        dropout: Dropout probability applied to attention scores
                 Prevents the model from relying too heavily on specific positions

        KEY CONSTRAINT:
        d_model must be divisible by h because we split d_model across h heads
        Example: d_model=512, h=8 means each head gets 512/8=64 dimensions
        """
        super().__init__()

        # Store the model dimension
        self.d_model = d_model

        # Store the number of attention heads
        self.h = h

        # CHECK: Make sure d_model is evenly divisible by number of heads
        # If not, we can't split the dimensions evenly across heads
        # Example: 512 dimensions with 8 heads = 64 dimensions per head (works!)
        # Example: 500 dimensions with 8 heads = 62.5 dimensions per head (error!)
        assert d_model % h == 0, "d_model is not divisible by h"

        # Calculate dimensions per head
        # d_k is the dimension each head works with
        # Example: 512 / 8 = 64 dimensions per head
        self.d_k = d_model // h

        # CREATE PROJECTION MATRICES FOR QUERIES
        # These transform the input into query vectors
        # Input shape: (batch, seq_len, d_model)
        # Output shape: (batch, seq_len, d_model)
        #
        # WHAT ARE QUERIES?
        # Queries represent "what I'm looking for"
        # Like asking a question: "What words should I pay attention to?"
        self.w_q = nn.Linear(d_model, d_model)

        # CREATE PROJECTION MATRICES FOR KEYS
        # These transform the input into key vectors
        # Keys represent "what information I have"
        #
        # QUERY-KEY INTERACTION:
        # We compare queries to keys to determine attention weights
        # High similarity between query and key = high attention
        self.w_k = nn.Linear(d_model, d_model)

        # CREATE PROJECTION MATRICES FOR VALUES
        # These transform the input into value vectors
        # Values represent "the actual content to retrieve"
        #
        # THE RELATIONSHIP:
        # Keys/Queries determine WHERE to look (the weights)
        # Values determine WHAT to retrieve (the content)
        self.w_v = nn.Linear(d_model, d_model)

        # CREATE OUTPUT PROJECTION MATRIX
        # After concatenating all heads, project back to d_model
        # Input: (batch, seq_len, d_model) - concatenated from all heads
        # Output: (batch, seq_len, d_model) - final output
        #
        # WHY NEEDED?
        # Allows the model to mix information from different heads
        # and learn how to combine their different perspectives
        self.w_o = nn.Linear(d_model, d_model)

        # Dropout applied to attention scores
        # This randomly zeros out some attention weights during training
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        """
        THE CORE ATTENTION MECHANISM - Scaled Dot-Product Attention
        This is where the actual "attention" computation happens.

        INPUTS:
        query: What we're looking for (batch, h, seq_len, d_k)
        key: What's available to look at (batch, h, seq_len, d_k)
        value: The actual content to retrieve (batch, h, seq_len, d_k)
        mask: Optional mask to prevent attention to certain positions
        dropout: Dropout layer for regularization

        OUTPUTS:
        output: Attention-weighted values (batch, h, seq_len, d_k)
        attention_scores: The attention weights (batch, h, seq_len, seq_len)

        THE PROCESS:
        1. Compute similarity between queries and keys (dot product)
        2. Scale by sqrt(d_k) to prevent large values
        3. Apply mask (if provided) to block certain positions
        4. Apply softmax to get probabilities
        5. Apply dropout for regularization
        6. Multiply by values to get weighted output
        """
        # Get the dimension of keys (d_k)
        # query shape: (batch, h, seq_len, d_k)
        # So query.shape[-1] gives us d_k (the last dimension)
        d_k = query.shape[-1]

        # STEP 1: COMPUTE ATTENTION SCORES (scaled dot-product)
        #
        # query @ key.transpose(-2, -1) performs matrix multiplication:
        # (batch, h, seq_len, d_k) @ (batch, h, d_k, seq_len)
        # = (batch, h, seq_len, seq_len)
        #
        # WHAT THIS MEANS:
        # For each query position, we compute similarity with ALL key positions
        # Result[i,j] = how much position i should attend to position j
        #
        # key.transpose(-2, -1) swaps the last two dimensions:
        # (batch, h, seq_len, d_k) -> (batch, h, d_k, seq_len)
        # This lets us do the matrix multiplication
        #
        # WHY DIVIDE BY sqrt(d_k)?
        # When d_k is large, dot products can become very large
        # Large values push softmax into regions with tiny gradients
        # Scaling prevents this, keeping gradients healthy
        # It's like normalizing to prevent numbers from exploding
        attention_scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)

        # STEP 2: APPLY MASK (if provided)
        #
        # Masks are used to prevent attention to certain positions:
        # - In decoder: prevent looking at future words (causal masking)
        # - For padding: prevent attending to padding tokens
        #
        # mask == 0 identifies positions that should be masked
        # masked_fill_ sets those positions to -1e9 (very large negative number)
        #
        # WHY -1e9?
        # After softmax, exp(-1e9) ≈ 0, so these positions get zero attention
        # It's like saying "completely ignore these positions"
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)

        # STEP 3: APPLY SOFTMAX
        #
        # Converts scores to probabilities that sum to 1
        # dim=-1 means softmax across the last dimension (across all key positions)
        #
        # WHAT THIS DOES:
        # Each row becomes a probability distribution
        # High scores -> high probability (more attention)
        # Low scores -> low probability (less attention)
        #
        # Result: (batch, h, seq_len, seq_len) where each value is between 0 and 1
        # and each row sums to 1
        attention_scores = attention_scores.softmax(dim=-1)

        # STEP 4: APPLY DROPOUT (only during training)
        #
        # Randomly zeros out some attention weights
        # Forces the model not to rely too heavily on specific positions
        # Makes the model more robust
        if dropout is not None:
            attention_scores = dropout(attention_scores)

        # STEP 5: MULTIPLY ATTENTION WEIGHTS WITH VALUES
        #
        # attention_scores: (batch, h, seq_len, seq_len) - the weights
        # value: (batch, h, seq_len, d_k) - the content
        #
        # Result: (batch, h, seq_len, d_k)
        #
        # WHAT THIS MEANS:
        # For each position, we take a weighted average of all value vectors
        # Positions with high attention weights contribute more
        # This is the actual "attending" - gathering relevant information
        output = attention_scores @ value

        # Return both the output and the attention scores
        # Attention scores are useful for visualization and interpretation
        return output, attention_scores

    def forward(self, q, k, v, mask):
        """
        THE MAIN FORWARD PASS
        Takes queries, keys, values and computes multi-head attention.

        INPUTS:
        q: Query input (batch, seq_len, d_model)
        k: Key input (batch, seq_len, d_model)
        v: Value input (batch, seq_len, d_model)
        mask: Optional mask (batch, 1, seq_len, seq_len) or similar

        OUTPUT:
        Attention output (batch, seq_len, d_model)

        THE FLOW:
        Input -> Project to Q,K,V -> Split into heads -> Compute attention per head ->
        Concatenate heads -> Project output
        """
        # STEP 1: PROJECT INPUTS TO QUERY, KEY, VALUE SPACES
        #
        # Apply learned linear transformations to create Q, K, V
        # Each projection: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        #
        # WHY PROJECT?
        # The projections let the model learn what makes a good query, key, or value
        # Different tasks might need different projections
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        # STEP 2: SPLIT INTO MULTIPLE HEADS
        #
        # We need to reshape from (batch, seq_len, d_model) to (batch, h, seq_len, d_k)
        # This splits d_model dimensions across h heads
        #
        # RESHAPING BREAKDOWN FOR QUERY:
        #
        # Original: (batch, seq_len, d_model)
        # Example: (32, 50, 512) - 32 sentences, 50 words, 512 dimensions
        #
        # Step A: view(batch, seq_len, h, d_k)
        # Reshapes to (32, 50, 8, 64) - split 512 into 8 heads of 64 dimensions
        # query.shape[0] = batch size = 32
        # query.shape[1] = seq_len = 50
        # self.h = number of heads = 8
        # self.d_k = dimensions per head = 64
        #
        # Step B: transpose(1, 2)
        # Swaps seq_len and h dimensions
        # (32, 50, 8, 64) -> (32, 8, 50, 64)
        # Now: (batch, heads, seq_len, d_k)
        #
        # WHY THIS ORDER?
        # We want heads as a separate batch-like dimension so each head
        # can compute attention independently in parallel
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(
            1, 2
        )

        # Do the same reshaping for keys and values
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(
            1, 2
        )

        # STEP 3: COMPUTE ATTENTION FOR ALL HEADS IN PARALLEL
        #
        # The attention function processes all heads simultaneously
        # Each head attends to different aspects of the input
        #
        # Input shapes: (batch, h, seq_len, d_k) for query, key, value
        # Output x: (batch, h, seq_len, d_k) - attention output for all heads
        # Output attention_scores: (batch, h, seq_len, seq_len) - attention weights
        x, self.attention_scores = MultiHeadAttentionBlock.attention(
            query, key, value, mask, self.dropout
        )

        # STEP 4: CONCATENATE ALL HEADS
        #
        # We need to combine the h heads back into a single vector
        # (batch, h, seq_len, d_k) -> (batch, seq_len, d_model)
        #
        # RESHAPING BREAKDOWN:
        #
        # Current: (batch, h, seq_len, d_k) = (32, 8, 50, 64)
        #
        # Step A: transpose(1, 2)
        # Swap heads and seq_len back
        # (32, 8, 50, 64) -> (32, 50, 8, 64)
        #
        # Step B: contiguous()
        # After transpose, memory might not be contiguous
        # contiguous() reorganizes memory for efficient processing
        # This is a technical requirement for view() to work correctly
        #
        # Step C: view(batch, seq_len, h * d_k)
        # Flatten the last two dimensions
        # (32, 50, 8, 64) -> (32, 50, 512)
        # This concatenates all heads: 8 heads × 64 dims = 512 dims total
        # x.shape[0] = batch = 32
        # -1 = infer this dimension = seq_len = 50
        # self.h * self.d_k = 8 * 64 = 512 = d_model
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        # STEP 5: FINAL OUTPUT PROJECTION
        #
        # Project the concatenated heads through final linear layer
        # (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        #
        # WHY NEEDED?
        # This allows the model to learn how to combine information from all heads
        # Each head provides different information, this layer mixes them together
        return self.w_o(x)


class ResidualConnection(nn.Module):
    """
    WHAT IT DOES:
    Implements a residual (skip) connection with layer normalization.
    This is a crucial component that makes deep transformers trainable.

    WHY WE NEED IT:
    Deep neural networks suffer from vanishing gradients - information gets lost
    as it passes through many layers. Residual connections create "shortcuts" that
    let information flow directly through the network.

    THE FORMULA:
    output = x + Dropout(Sublayer(LayerNorm(x)))

    Where:
    - x is the input
    - LayerNorm normalizes the input
    - Sublayer is the actual layer (attention or feed-forward)
    - Dropout is for regularization
    - The + adds the original input back (the "residual" part)

    ANALOGY:
    Think of it like taking notes while reading a book:
    - You read the original text (x)
    - You add your notes in the margins (Sublayer output)
    - The final version has both original text + notes (x + Sublayer)
    You don't replace the original, you add to it.

    WHY IT WORKS:
    If a layer learns something harmful, the residual connection lets the network
    "ignore" it by making the sublayer output close to zero. The gradient always
    has a direct path back through the + operation.
    """

    def __init__(self, dropout: float) -> None:
        """
        SETTING UP THE LAYER:

        dropout: Dropout probability for regularization (e.g., 0.1 = 10%)
                 Applied to the sublayer output before adding to the residual
        """
        super().__init__()

        # Dropout layer for regularization
        # Applied after the sublayer computation
        self.dropout = nn.Dropout(dropout)

        # Layer normalization
        # Normalizes the input before passing to the sublayer
        # This helps stabilize training in deep networks
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        """
        THE FORWARD PASS
        Applies residual connection around a sublayer.

        INPUTS:
        x: Input tensor (batch, seq_len, d_model)
        sublayer: A function/layer to apply (e.g., attention or feed-forward)
                  Must be callable - we pass x to it

        OUTPUT:
        x + processed output (batch, seq_len, d_model)

        THE PROCESS:
        1. Normalize the input
        2. Pass normalized input through the sublayer
        3. Apply dropout to sublayer output
        4. Add back to original input (residual connection)

        NOTE ON ORDERING:
        This implements "Pre-LN" (Pre-Layer Normalization):
        Norm -> Sublayer -> Dropout -> Add

        The original Transformer paper used "Post-LN":
        Sublayer -> Dropout -> Add -> Norm

        Pre-LN is now more common because it's more stable for deep networks.
        """
        # STEP 1: Normalize input
        # Standardizes the values for more stable training
        normalized = self.norm(x)

        # STEP 2: Apply the sublayer (attention or feed-forward)
        # sublayer is a callable (function or nn.Module)
        # We pass the normalized input to it
        sublayer_output = sublayer(normalized)

        # STEP 3: Apply dropout to sublayer output
        # Randomly zeros some values for regularization
        dropped = self.dropout(sublayer_output)

        # STEP 4: Add residual connection
        # Add the processed output to the original input
        # This is the key innovation - creates a skip connection
        # If sublayer learns something bad, it can be ignored by making output ≈ 0
        # Gradients can flow directly through the + operation
        return x + dropped

        # The above can be written in one line (as in your original code):
        # return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    """
    WHAT IT DOES:
    A single encoder block in the transformer. This is one layer of the encoder stack.
    Each block has two main components:
    1. Multi-head self-attention (looks at relationships between words)
    2. Feed-forward network (processes each word independently)
    Both wrapped in residual connections with normalization.

    WHY WE NEED IT:
    The encoder transforms input sequences into rich representations that capture
    context and relationships. Each block refines these representations further.

    STRUCTURE:
    Input -> [Residual(Self-Attention)] -> [Residual(Feed-Forward)] -> Output

    ANALOGY:
    Think of editing an essay in two passes:
    1. First pass (attention): Look at how sentences relate to each other,
       understand context, find connections between ideas
    2. Second pass (feed-forward): Polish each sentence individually,
       improve word choice, refine each part
    Each encoder block does one complete editing pass.

    ARCHITECTURE FROM PAPER:
    x -> LayerNorm -> Self-Attention -> Dropout -> Add ->
         LayerNorm -> Feed-Forward -> Dropout -> Add -> output
    """

    def __init__(
        self,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
    ) -> None:
        """
        SETTING UP THE ENCODER BLOCK:

        self_attention_block: The multi-head attention layer
                             Already initialized with d_model, h, dropout
                             This will compute attention over the input sequence

        feed_forward_block: The feed-forward network
                           Already initialized with d_model, d_ff, dropout
                           This will process each position independently

        dropout: Dropout probability for residual connections
                 Applied after each sub-layer before adding residual

        WHY PASS PRE-BUILT BLOCKS?
        This design allows flexibility - you can customize attention and
        feed-forward blocks with different parameters and reuse them.
        """
        super().__init__()

        # Store the self-attention block
        # This is the multi-head attention that looks at relationships
        # within the input sequence (encoder attending to itself)
        self.self_attention_block = self_attention_block

        # Store the feed-forward block
        # This processes each position independently after attention
        self.feed_forward_block = feed_forward_block

        # Create TWO residual connections
        # One for attention, one for feed-forward
        #
        # nn.ModuleList is like a Python list but for PyTorch modules
        # It ensures the modules are properly registered and their
        # parameters are included when you call model.parameters()
        #
        # We create 2 separate ResidualConnection instances:
        # [0] wraps the self-attention block
        # [1] wraps the feed-forward block
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(dropout=dropout) for _ in range(2)]
        )

    def forward(self, x, src_mask):
        """
        THE FORWARD PASS
        Processes input through attention then feed-forward, with residual connections.

        INPUTS:
        x: Input tensor (batch, seq_len, d_model)
           The encoded representation of the input sequence

        src_mask: Source mask (batch, 1, 1, seq_len) or similar
                  Used to ignore padding tokens in the input
                  Prevents attention to padding positions

        OUTPUT:
        Processed tensor (batch, seq_len, d_model)
        Same shape as input, but with refined representations

        THE FLOW:
        Input -> Self-Attention with residual -> Feed-Forward with residual -> Output
        """
        # STEP 1: APPLY SELF-ATTENTION WITH RESIDUAL CONNECTION
        #
        # self.residual_connections[0] applies:
        # x + Dropout(Sublayer(LayerNorm(x)))
        #
        # The sublayer here is a lambda function that calls self-attention
        #
        # SELF-ATTENTION EXPLAINED:
        # self_attention_block(x, x, x, src_mask) means:
        # - Query = x (what we're looking for)
        # - Key = x (what we're looking at)
        # - Value = x (what we're retrieving)
        # All three come from the same input - that's why it's "self" attention
        #
        # WHAT'S HAPPENING:
        # Each position looks at ALL positions in the input (including itself)
        # to gather relevant context. The mask prevents looking at padding.
        #
        # WHY LAMBDA?
        # ResidualConnection.forward expects a callable (function) as sublayer
        # Lambda creates an anonymous function that:
        # - Takes x as input
        # - Calls self_attention_block with (x, x, x, src_mask)
        # - Returns the attention output
        x = self.residual_connections[0](
            x, lambda x: self.self_attention_block(x, x, x, src_mask)
        )

        # STEP 2: APPLY FEED-FORWARD WITH RESIDUAL CONNECTION
        #
        # After attention gathered context, now process each position independently
        #
        # self.residual_connections[1] applies:
        # x + Dropout(FeedForward(LayerNorm(x)))
        #
        # Pass x and a lambda that calls feed_forward_block
        x = self.residual_connections[1](x, lambda x: self.feed_forward_block(x))

        return x


class Encoder(nn.Module):
    """
    WHAT IT DOES:
    The complete encoder stack - multiple encoder blocks stacked on top of each other.
    The paper uses 6 identical layers (N=6), but you can use any number.

    WHY WE NEED IT:
    Single encoder block captures some patterns and relationships.
    Stacking multiple blocks allows progressively more abstract representations.
    Lower layers might capture simple patterns (syntax, word relationships).
    Higher layers capture complex patterns (semantics, long-range dependencies).

    STRUCTURE:
    Input -> EncoderBlock 1 -> EncoderBlock 2 -> ... -> EncoderBlock N ->
    Final LayerNorm -> Output

    ANALOGY:
    Like reading comprehension in multiple passes:
    - First pass: Understand individual sentences and basic connections
    - Second pass: Understand paragraph-level relationships
    - Third pass: Understand document-level themes
    - Fourth pass: Understand subtle implications
    Each pass (encoder block) builds on the previous understanding.

    OUTPUT:
    The encoder produces a rich representation of the input that captures
    all the contextual information. This is used by:
    - The decoder (in encoder-decoder models like translation)
    - A classifier (in encoder-only models like BERT)
    """

    def __init__(self, layers: nn.ModuleList) -> None:
        """
        SETTING UP THE ENCODER:

        layers: A ModuleList of EncoderBlock instances
                Example: nn.ModuleList([EncoderBlock(...) for _ in range(6)])
                The paper uses 6 identical blocks, but any number works

        WHY ModuleList?
        nn.ModuleList properly registers all the blocks as submodules.
        This ensures:
        - Their parameters are included in encoder.parameters()
        - They move to GPU when you call encoder.to('cuda')
        - They're saved when you save the model
        - They switch to training/eval mode properly
        """
        super().__init__()

        # Store the list of encoder blocks
        # Each block will be applied sequentially
        self.layers = layers

        # Final layer normalization
        # Applied after all encoder blocks
        #
        # WHY FINAL NORM?
        # Stabilizes the output before passing to the next component
        # (decoder or classifier). Ensures the output has a consistent scale.
        # This is part of the "Pre-LN" (Pre-Layer Normalization) architecture
        # which is more stable than the original "Post-LN" design.
        self.norm = LayerNormalization()

    def forward(self, x, mask):
        """
        THE FORWARD PASS
        Passes input through all encoder blocks sequentially, then normalizes.

        INPUTS:
        x: Input tensor (batch, seq_len, d_model)
           This comes from InputEmbedding + PositionalEncoding
           Example: (32, 50, 512) - 32 sentences, 50 words, 512 dims

        mask: Source mask (batch, 1, 1, seq_len) or similar
              Prevents attention to padding tokens
              Example: If sentence is 30 words but padded to 50,
                      mask marks the last 20 positions as invalid

        OUTPUT:
        Encoded representation (batch, seq_len, d_model)
        Same shape as input, but now each position contains rich
        contextual information from the entire sequence

        THE FLOW:
        Input -> Block 1 -> Block 2 -> Block 3 -> ... -> Block N ->
        Final Norm -> Output

        Each block refines the representation, building more abstract
        and contextual understanding.
        """
        # SEQUENTIAL PROCESSING:
        # Pass the input through each encoder block one by one
        #
        # The output of block i becomes the input to block i+1
        # Each block refines the representation further
        #
        # WHAT'S HAPPENING:
        # - Block 1: Takes embedded input, adds initial context
        # - Block 2: Takes Block 1 output, adds more complex patterns
        # - Block 3: Takes Block 2 output, adds even deeper understanding
        # - ... and so on
        #
        # The same mask is used for all blocks - it's the input mask
        # that marks which positions are padding and should be ignored
        for layer in self.layers:
            x = layer(x, mask)

        # FINAL NORMALIZATION:
        # After all blocks, apply one final layer normalization
        #
        # WHY?
        # 1. Ensures output has consistent scale
        # 2. Part of Pre-LN architecture (norm at the end)
        # 3. Stabilizes values before passing to decoder/classifier
        # 4. Makes training more stable in very deep networks
        return self.norm(x)


class DecoderBlock(nn.Module):
    """
    WHAT IT DOES:
    A single decoder block in the transformer. This is one layer of the decoder stack.
    Each block has THREE main components:
    1. Masked self-attention (looks at previously generated output)
    2. Cross-attention (looks at encoder output - the input sequence)
    3. Feed-forward network (processes each position independently)
    All wrapped in residual connections with normalization.

    WHY WE NEED IT:
    The decoder generates output sequences one token at a time, using both:
    - What it has generated so far (self-attention)
    - What the input was (cross-attention with encoder output)

    STRUCTURE:
    Input -> [Residual(Masked Self-Attention)] ->
             [Residual(Cross-Attention with Encoder)] ->
             [Residual(Feed-Forward)] -> Output

    ANALOGY:
    Like translating a sentence from English to French:
    1. Self-attention: Look at the French words you've already written
       (context of your translation so far)
    2. Cross-attention: Look at the original English sentence
       (what you're translating FROM)
    3. Feed-forward: Process and refine each French word

    The decoder builds the output word by word, always looking back at:
    - The output generated so far (can't look ahead - that would be cheating!)
    - The input from the encoder (can look at everything)

    KEY DIFFERENCE FROM ENCODER:
    Encoder: Only self-attention (input attending to input)
    Decoder: Self-attention + Cross-attention (output attending to output AND input)
    """

    def __init__(
        self,
        self_attention_block: MultiHeadAttentionBlock,
        cross_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
    ) -> None:
        """
        SETTING UP THE DECODER BLOCK:

        self_attention_block: Multi-head attention for decoder self-attention
                             The decoder looks at its own previous outputs
                             Must use causal masking (can't see future tokens)

        cross_attention_block: Multi-head attention for encoder-decoder attention
                              The decoder looks at the encoder output
                              Queries come from decoder, Keys/Values from encoder

        feed_forward_block: Feed-forward network
                           Processes each position independently after attention

        dropout: Dropout probability for residual connections

        WHY TWO ATTENTION BLOCKS?
        - Self-attention: Understand context in the output sequence so far
        - Cross-attention: Get relevant information from the input sequence
        Both are needed for sequence-to-sequence tasks like translation.
        """
        super().__init__()

        # Store the self-attention block
        # This is MASKED self-attention - decoder attends to its own output
        # The mask prevents looking at future positions (positions we haven't generated yet)
        self.self_attention_block = self_attention_block

        # Store the cross-attention block
        # This is encoder-decoder attention - decoder attends to encoder output
        # Queries: from decoder (what we're looking for)
        # Keys/Values: from encoder (the input information)
        self.cross_attention_block = cross_attention_block

        # Store the feed-forward block
        # Processes each position independently after both attention mechanisms
        self.feed_forward_block = feed_forward_block

        # Create THREE residual connections
        # [0] wraps self-attention
        # [1] wraps cross-attention
        # [2] wraps feed-forward
        #
        # NOTE: Your code had typo "residual_connection" (singular)
        # Changed to "residual_connections" (plural) for consistency
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(dropout=dropout) for _ in range(3)]
        )

    def forward(self, x, encoder_output, src_mask, target_mask):
        """
        THE FORWARD PASS
        Processes decoder input through three sub-layers with residual connections.

        INPUTS:
        x: Decoder input (batch, target_seq_len, d_model)
           The embedded target sequence (what we're generating)
           During training: The correct output sequence (teacher forcing)
           During inference: The sequence generated so far

        encoder_output: Output from the encoder (batch, src_seq_len, d_model)
                       The encoded representation of the input sequence
                       This is what we're "reading" to generate output

        src_mask: Source mask (batch, 1, 1, src_seq_len)
                 Prevents attention to padding in the encoder output
                 Marks which positions in the input are valid

        target_mask: Target mask (batch, 1, target_seq_len, target_seq_len)
                    Two purposes:
                    1. Prevents attention to padding in target
                    2. CAUSAL MASKING: Prevents attention to future positions
                       (can only see previous words, not upcoming ones)

        OUTPUT:
        Processed tensor (batch, target_seq_len, d_model)
        Refined representation of the decoder sequence

        THE FLOW:
        Decoder Input -> Masked Self-Attention -> Cross-Attention -> Feed-Forward -> Output
        """
        # STEP 1: MASKED SELF-ATTENTION WITH RESIDUAL CONNECTION
        #
        # The decoder looks at its own output sequence (what it generated so far)
        #
        # MASKED SELF-ATTENTION:
        # self_attention_block(x, x, x, target_mask)
        # - Query = x (current decoder state)
        # - Key = x (previous decoder positions)
        # - Value = x (information from previous positions)
        #
        # THE MASK IS CRUCIAL:
        # target_mask has two jobs:
        # 1. Mark padding positions (ignore them)
        # 2. CAUSAL MASK: Upper triangular mask that prevents position i
        #    from attending to positions > i
        #
        # Example causal mask for sequence length 4:
        # [[1, 0, 0, 0],   <- position 0 only sees position 0
        #  [1, 1, 0, 0],   <- position 1 sees positions 0,1
        #  [1, 1, 1, 0],   <- position 2 sees positions 0,1,2
        #  [1, 1, 1, 1]]   <- position 3 sees positions 0,1,2,3
        #
        # WHY?
        # During generation, we don't know future words yet!
        # At position 2, we're generating word 2, so we can only use words 0,1
        #
        # FIXED BUG IN YOUR CODE:
        # Your original: lambda: self.self_attention_block(x, x, x, target_mask)
        # Problem: lambda with no parameters can't receive x from ResidualConnection
        #
        # CORRECT: lambda x: ... (lambda must accept x as parameter)
        x = self.residual_connections[0](
            x, lambda x: self.self_attention_block(x, x, x, target_mask)
        )

        # STEP 2: CROSS-ATTENTION WITH RESIDUAL CONNECTION
        #
        # The decoder looks at the encoder output (the input sequence)
        # This is where the decoder "reads" the input to generate output
        #
        # CROSS-ATTENTION (ENCODER-DECODER ATTENTION):
        # cross_attention_block(x, encoder_output, encoder_output, src_mask)
        # - Query = x (from decoder - "what am I looking for?")
        # - Key = encoder_output (from encoder - "what information is available?")
        # - Value = encoder_output (from encoder - "what content to retrieve?")
        #
        # THIS IS THE KEY INTERACTION:
        # The decoder asks "what from the input is relevant to what I'm generating now?"
        # For each decoder position, it attends to all encoder positions
        #
        # EXAMPLE (English to French translation):
        # Generating French word "chat" (cat)
        # Query: "I'm generating a noun, what should I look at in English?"
        # Cross-attention looks at English input and finds "cat" has high relevance
        # Retrieves information about "cat" to help generate "chat"
        #
        # THE MASK:
        # src_mask prevents attending to padding in the encoder output
        # No causal masking here - we can look at the ENTIRE input sequence
        # (we already have the full input, unlike output which we generate step by step)
        #
        # FIXED BUG IN YOUR CODE:
        # Your original: self.residual_connection[1](x, encoder_output, encoder_output, src_mask)
        # Problem: ResidualConnection expects (x, sublayer), not (x, key, value, mask)
        #
        # CORRECT: Pass lambda that calls cross_attention_block
        x = self.residual_connections[1](
            x,
            lambda x: self.cross_attention_block(
                x, encoder_output, encoder_output, src_mask
            ),
        )

        # STEP 3: FEED-FORWARD WITH RESIDUAL CONNECTION
        #
        # After gathering information from:
        # 1. Previous decoder outputs (self-attention)
        # 2. Encoder outputs (cross-attention)
        # Now process each position independently
        #
        # This refines and transforms the combined information
        #
        # FIXED BUG IN YOUR CODE:
        # Your original: self.residual_connection[2](x, self.feed_forward_block)
        # Problem: Passing the module itself, not calling it
        #
        # CORRECT: Pass lambda that calls the feed_forward_block
        x = self.residual_connections[2](x, lambda x: self.feed_forward_block(x))

        return x


class Decoder(nn.Module):
    """
    WHAT IT DOES:
    The complete decoder stack - multiple decoder blocks stacked on top of each other.
    Like the encoder, the paper uses 6 identical layers (N=6).

    WHY WE NEED IT:
    Single decoder block captures some patterns. Stacking multiple blocks allows
    progressively more complex generation strategies and better understanding of
    both the input (from encoder) and output (being generated).

    STRUCTURE:
    Decoder Input -> DecoderBlock 1 -> DecoderBlock 2 -> ... -> DecoderBlock N ->
    Final LayerNorm -> Output

    ANALOGY:
    Like writing an essay in multiple drafts:
    - First draft: Basic translation of ideas, rough structure
    - Second draft: Better word choice, improved connections
    - Third draft: Polish grammar, refine subtle meanings
    - Fourth draft: Perfect the style, ensure coherence
    Each pass (decoder block) refines the output further.

    OUTPUT:
    The decoder produces a representation for each output position that will be
    used to predict the actual tokens (via a final linear layer + softmax).

    KEY DIFFERENCE FROM ENCODER:
    - Encoder: Processes complete input sequence
    - Decoder: Generates output autoregressively (one token at a time)
    - Decoder: Uses both self-attention AND cross-attention
    """

    def __init__(self, layers: nn.ModuleList) -> None:
        """
        SETTING UP THE DECODER:

        layers: A ModuleList of DecoderBlock instances
                Example: nn.ModuleList([DecoderBlock(...) for _ in range(6)])
                The paper uses 6 identical blocks

        WHY ModuleList?
        Same as encoder - properly registers all blocks as submodules
        for parameters, GPU transfer, saving/loading, train/eval modes
        """
        super().__init__()

        # Store the list of decoder blocks
        # Each block will be applied sequentially
        self.layers = layers

        # Final layer normalization
        # Applied after all decoder blocks
        #
        # WHY?
        # Stabilizes output before the final projection to vocabulary
        # Ensures consistent scale for the linear layer that predicts tokens
        self.norm = LayerNormalization()

    def forward(self, x, encoder_output, src_mask, target_mask):
        """
        THE FORWARD PASS
        Passes decoder input through all decoder blocks sequentially, then normalizes.

        INPUTS:
        x: Decoder input (batch, target_seq_len, d_model)
           Comes from target embedding + positional encoding

           DURING TRAINING:
           The complete target sequence (with teacher forcing)
           Example: French sentence "le chat noir" for translation

           DURING INFERENCE:
           The sequence generated so far
           Example: Start with <START>, generate one word at a time
           First pass: "<START>"
           Second pass: "<START> le"
           Third pass: "<START> le chat"
           And so on...

        encoder_output: Encoder's output (batch, src_seq_len, d_model)
                       The encoded input sequence - what we're translating FROM
                       Passed to every decoder block for cross-attention

        src_mask: Source mask (batch, 1, 1, src_seq_len)
                 Marks valid positions in the input sequence
                 Prevents attention to padding in encoder output

        target_mask: Target mask (batch, 1, target_seq_len, target_seq_len)
                    Causal mask + padding mask for target sequence
                    Prevents looking at future positions and padding

        OUTPUT:
        Decoded representation (batch, target_seq_len, d_model)
        This will be passed to a final linear layer + softmax to predict tokens

        THE FLOW:
        Decoder Input -> Block 1 -> Block 2 -> ... -> Block N -> Final Norm -> Output

        Each block:
        1. Looks at previous decoder outputs (self-attention)
        2. Looks at encoder output (cross-attention)
        3. Processes the information (feed-forward)
        """
        # SEQUENTIAL PROCESSING:
        # Pass through each decoder block one by one
        #
        # Each block takes:
        # - x: the current decoder state (refined by previous blocks)
        # - encoder_output: the input representation (same for all blocks)
        # - src_mask: input padding mask (same for all blocks)
        # - target_mask: output causal + padding mask (same for all blocks)
        #
        # WHAT'S HAPPENING:
        # - Block 1: Initial understanding of output context and input
        # - Block 2: Deeper understanding, better alignment with input
        # - Block 3: Even more refined generation strategy
        # - ... and so on
        #
        # Each layer builds on the previous, creating progressively better
        # representations for generating the output sequence
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, target_mask)

        # FINAL NORMALIZATION:
        # After all blocks, apply one final layer normalization
        #
        # WHY?
        # 1. Stabilizes the output values
        # 2. Prepares for the final projection layer (Linear + Softmax)
        # 3. Ensures consistent scale across different examples
        # 4. Part of the Pre-LN architecture design
        return self.norm(x)


class ProjectionLayer(nn.Module):
    """
    WHAT IT DOES:
    The final layer of the Transformer decoder. Converts the decoder's
    context-rich numerical representations back into vocabulary probabilities.

    WHY WE NEED IT:
    The decoder outputs d_model-dimensional vectors (e.g., 512 numbers per position).
    To generate actual words, we need probabilities over the entire vocabulary.
    This layer maps from "feature space" (512 dimensions) to "vocabulary space"
    (30,000 words).

    ANALOGY:
    Think of it like a translator at the United Nations:
    - Decoder outputs: Complex thoughts in "transformer language" (512-dimensional vectors)
    - Projection layer: The translator who converts those thoughts into actual words
    - Output: Probabilities for each possible word in 30,000 languages

    THE PROCESS:
    Input vector (512 dims) -> Linear transformation -> Logits (30,000 dims) ->
    Log-Softmax -> Log-probabilities (sum to 0 in log space)

    FROM THE PAPER:
    "We use learned embeddings to convert the input tokens and output tokens
    to d_model dimensional vectors. We also share the same weight matrix
    between the two embedding layers and the pre-softmax linear transformation."

    IMPORTANT NOTE:
    Many implementations share the embedding weights between:
    1. Input embedding layer (vocab_size -> d_model)
    2. Output projection layer (d_model -> vocab_size)
    This saves parameters and works well empirically.
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        """
        SETTING UP THE LAYER:

        d_model: Size of decoder output vectors (e.g., 512)
                 This is the "feature dimension" containing contextual information

        vocab_size: Total number of unique tokens in vocabulary (e.g., 30,000)
                   This includes words, subwords, punctuation, special tokens

        PARAMETER COUNT:
        The linear layer has: d_model * vocab_size + vocab_size parameters
        Example: 512 * 30,000 = 15.36 million weights + 30,000 biases
                 This is typically the largest layer in the entire transformer!
        """
        super().__init__()

        # THE LINEAR PROJECTION LAYER
        #
        # Input: d_model dimensions (contextual representation from decoder)
        # Output: vocab_size dimensions (one score per word in vocabulary)
        #
        # WHAT ARE LOGITS?
        # Raw, unnormalized scores for each vocabulary token
        # Higher logit = model thinks this word is more likely
        #
        # SHAPE TRANSFORMATION:
        # Input:  (batch, seq_len, d_model)   -> e.g., (32, 50, 512)
        # Output: (batch, seq_len, vocab_size) -> e.g., (32, 50, 30,000)
        #
        # For each position in the sequence, we get scores for ALL vocabulary words
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        THE FORWARD PASS

        INPUT: x from decoder output
               Shape: (batch_size, seq_len, d_model)
               Example: (32, 50, 512) = 32 sentences, 50 positions, 512 features each

        OUTPUT: Log-probabilities over vocabulary for each position
                Shape: (batch_size, seq_len, vocab_size)
                Example: (32, 50, 30,000)
                Each position has a distribution over 30,000 possible next words

        STEP-BY-STEP:

        1. LINEAR TRANSFORMATION:
           Apply the learned weight matrix
           (batch, seq_len, d_model) @ (d_model, vocab_size) = (batch, seq_len, vocab_size)
           Result: Raw logits (unnormalized scores)

        2. LOG-SOFTMAX:
           Convert logits to log-probabilities

           WHY LOG-SOFTMAX INSTEAD OF SOFTMAX?
           - Numerical stability: log(softmax) is more stable than softmax then log
           - Training efficiency: PyTorch's CrossEntropyLoss expects log_softmax + NLLLoss
           - Equivalent: log_softmax(logits) + CrossEntropyLoss = softmax(logits) + NLLLoss

           WHAT DOES SOFTMAX DO?
           Converts raw scores into probabilities that sum to 1:
           P(word_i) = exp(logit_i) / sum(exp(logit_j) for all j)

           LOG-SOFTMAX:
           log(P(word_i)) = logit_i - log(sum(exp(logit_j) for all j))
           The probabilities sum to 1 (in probability space),
           log-probabilities sum to 0 (in log space)

           dim=-1: Apply softmax across the vocabulary dimension (last dimension)
           Each row becomes a valid probability distribution
        """
        # STEP 1: Linear projection to vocabulary space
        # Shape: (batch, seq_len, d_model) -> (batch, seq_len, vocab_size)
        logits = self.proj(x)

        # STEP 2: Convert to log-probabilities
        # dim=-1 applies softmax across vocab_size dimension
        # Result: Each position has log-probabilities summing to 0
        return torch.log_softmax(logits, dim=-1)


class Transformer(nn.Module):
    """
    WHAT IT DOES:
    The complete Transformer model combining encoder and decoder,
    embeddings, positional encodings, and the final projection layer.
    This class orchestrates the full sequence-to-sequence architecture.

    WHY WE NEED IT:
    Separates responsibilities into components:
    - Embedding layers convert token IDs to vectors
    - Positional encodings add position information
    - Encoder processes source sequence to generate context
    - Decoder generates output sequence step-by-step using context
    - Projection layer converts decoder outputs to vocabulary scores
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: InputEmbedding,
        target_embed: InputEmbedding,
        src_pos: PositionalEncoding,
        target_pos: PositionalEncoding,
        projection_layer: ProjectionLayer,
        *args,
        **kwargs,
    ) -> None:
        """
        Initializes the Transformer with its components.

        Args:
            encoder: Encoder stack
            decoder: Decoder stack
            src_embed: Embedding layer for source tokens
            target_embed: Embedding layer for target tokens
            src_pos: Positional encoding for source sequence
            target_pos: Positional encoding for target sequence
            projection_layer: Final layer projecting to vocabulary space
        """
        super().__init__(*args, **kwargs)

        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.target_embed = target_embed
        self.src_pos = src_pos
        self.target_pos = target_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        """
        Encodes the source input.

        Steps:
        1. Source token IDs are embedded into vectors.
        2. Positional encoding added to embeddings.
        3. Encoder processes the sequence with masking for padding tokens.

        Args:
            src: Tensor of source token IDs (batch, src_seq_len)
            src_mask: Mask tensor to ignore padding tokens in source

        Returns:
            Encoded source representation (batch, src_seq_len, d_model)
        """
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, encoder_output, src_mask, target, target_mask):
        """
        Decodes the target output given encoder context.

        Steps:
        1. Target token IDs embedded.
        2. Positional encoding added to embeddings.
        3. Decoder attends to previous outputs (masked) and encoder output.
        4. Outputs decoder representation.

        Args:
            encoder_output: Encoder's output representation
            src_mask: Mask for source padding tokens
            target: Target token IDs (batch, target_seq_len)
            target_mask: Mask for target (padding + causal)

        Returns:
            Decoder output representation (batch, target_seq_len, d_model)
        """
        target = self.target_embed(target)
        target = self.target_pos(target)
        return self.decoder(target, encoder_output, src_mask, target_mask)

    def project(self, x):
        """
        Projects decoder output to vocabulary logits and probabilities.

        Args:
            x: Decoder output representation (batch, seq_len, d_model)

        Returns:
            Log-probabilities over vocabulary (batch, seq_len, vocab_size)
        """
        return self.projection_layer(x)


def build_transformer(
    src_vocab_size: int,
    target_vocab_size: int,
    src_seq_length: int,
    target_seq_length: int,
    d_model: int = 512,
    N: int = 6,
    h: int = 8,
    dropout: float = 0.1,
    d_ff: int = 2048,
):
    """
    Constructs a Transformer model with specified hyperparameters.

    Args:
        src_vocab_size: Source vocabulary size
        target_vocab_size: Target vocabulary size
        src_seq_length: Max source sequence length
        target_seq_length: Max target sequence length
        d_model: Model dimension (embedding size)
        N: Number of encoder and decoder layers
        h: Number of attention heads
        dropout: Dropout probability
        d_ff: Feed-forward hidden layer size

    Returns:
        Initialized Transformer model
    """
    # Create embedding layers for source and target vocabularies
    src_embed = InputEmbedding(d_model=d_model, vocab_size=src_vocab_size)
    target_embed = InputEmbedding(d_model=d_model, vocab_size=target_vocab_size)

    # Create positional encoding modules for source and target sequences
    src_pos = PositionalEncoding(d_model=d_model, seq_len=src_seq_length, dropout=dropout)
    target_pos = PositionalEncoding(
        d_model=d_model, seq_len=target_seq_length, dropout=dropout
    )

    # Build the encoder stack
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention = MultiHeadAttentionBlock(
            d_model=d_model, h=h, dropout=dropout
        )
        feed_forward_block = FeedForwardBlock(d_model=d_model, d_ff=d_ff, dropout=dropout)
        encoder_block = EncoderBlock(
            self_attention_block=encoder_self_attention,
            feed_forward_block=feed_forward_block,
            dropout=dropout,
        )
        encoder_blocks.append(encoder_block)

    # Build the decoder stack
    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention = MultiHeadAttentionBlock(
            d_model=d_model, h=h, dropout=dropout
        )
        decoder_cross_attention = MultiHeadAttentionBlock(
            d_model=d_model, h=h, dropout=dropout
        )
        decoder_feed_forward = FeedForwardBlock(
            d_model=d_model, d_ff=d_ff, dropout=dropout
        )
        decoder_block = DecoderBlock(
            self_attention_block=decoder_self_attention,
            cross_attention_block=decoder_cross_attention,
            feed_forward_block=decoder_feed_forward,
            dropout=dropout,
        )
        decoder_blocks.append(decoder_block)

    # Create Encoder and Decoder instances
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))

    # Create final projection layer for the decoder
    projection_layer = ProjectionLayer(d_model=d_model, vocab_size=target_vocab_size)

    # Instantiate the Transformer with all components
    transformer = Transformer(
        encoder=encoder,
        decoder=decoder,
        src_embed=src_embed,
        src_pos=src_pos,
        target_embed=target_embed,
        target_pos=target_pos,
        projection_layer=projection_layer,
    )

    # Initialize model parameters with Xavier uniform initialization for better training
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer
