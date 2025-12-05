import math

import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, *args, **kwargs) -> None:
        """
        d_model: Size of the embedding vector (e.g., 512).
        vocab_size: Number of unique tokens in the vocabulary.
        """
        super().__init__(*args, **kwargs)
        self.d_model = d_model
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

    def forward(self, x):
        # Scale the embeddings by sqrt(d_model) as per the Transformer paper
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(
        self, d_model: int, seq_len: int, dropout: float, *args, **kwargs
    ) -> None:
        """
        d_model: Size of the embedding vector.
        seq_len: Maximum sequence length.
        dropout: Dropout rate.
        """
        super().__init__(*args, **kwargs)
        self.dropout = nn.Dropout(dropout)

        # Create positional encoding matrix (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        # Calculate the division term for the sine/cosine formula
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # Apply sine to even indices and cosine to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension and register as a non-trainable buffer
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # Add positional encoding to the input embeddings (x)
        # Slicing self.pe to match the current sequence length of x
        x = x + self.pe[:, : x.shape[1], :].requires_grad_(False)  # type: ignore
        return self.dropout(x)


class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 10**-6) -> None:
        """
        eps: Small value to prevent division by zero.
        """
        super().__init__()
        self.eps = eps

        # Learnable scaling (alpha/gamma) and shifting (bias/beta) parameters
        self.alpha = nn.Parameter(torch.ones(1))  # Scale parameter
        self.bias = nn.Parameter(torch.zeros(1))  # Shift parameter

    def forward(self, x):
        # Calculate mean and standard deviation across the last dimension (d_model)
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)

        # Normalize, then scale and shift
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):
    # This block is where the Transformer "thinks" after attention.
    # It processes each word's vector separately and non-linearly.
    def __init__(self, d_model: int, d_ff: int, dropout: float, *args, **kwargs) -> None:
        """
        d_model: Vector size in and out (e.g., 512).
        d_ff: Larger inner vector size (e.g., 2048).
        dropout: For preventing overfitting.
        """
        super().__init__(*args, **kwargs)

        # 1. EXPAND: Maps the small vector (d_model) to a big vector (d_ff)
        self.linear_1 = nn.Linear(d_model, d_ff)

        # Dropout layer: Applied after ReLU
        self.dropout = nn.Dropout(dropout)

        # 2. CONTRACT: Maps the big vector (d_ff) back to the original size (d_model)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # The whole operation: Linear (Expand) -> ReLU (Activate) -> Dropout -> Linear (Contract)
        # 1. self.linear_1(x): Expands vector size
        # 2. torch.relu(...): Adds non-linearity
        # 3. self.dropout(...): Randomly zeros out some elements
        # 4. self.linear_2(...): Contracts vector back to original size
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))


class MultiHeadAttentionBlock(nn.Module):
    # WHAT IT DOES: Allows the model to weigh the importance of different words
    # (Attention) and combine these results from multiple perspectives (Multi-Head).
    # This is the core mechanism of the Transformer.
    def __init__(self, d_model: int, dropout: float, h: int, *args, **kwargs) -> None:
        """
        d_model: Size of the input/output vector (e.g., 512).
        h: Number of attention heads (e.g., 8).
        d_k: Dimension of the Q, K, V vectors per head (d_model / h).
        """
        super().__init__(*args, **kwargs)

        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h

        # Linear layers to project input into Query (Q), Key (K), and Value (V)
        # They all map d_model -> d_model
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Output linear layer to combine the heads back into one vector
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        # 1. Calculate Attention Scores: Q * K_T / sqrt(d_k)
        d_k = query.shape[-1]
        attention_scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)

        # 2. Apply Masking: For decoder or padded tokens
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)

        # 3. Softmax: Convert scores to probabilities (weights)
        attention_scores = attention_scores.softmax(dim=-1)

        # 4. Dropout (if training)
        if dropout is not None:
            attention_scores = dropout(attention_scores)

        # 5. Multiply by Value: Weighted sum of V vectors
        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):
        # Apply the Q, K, V projection layers
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        # Split into 'h' heads and rearrange: (B, L, D) -> (B, L, H, d_k) -> (B, H, L, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(
            1, 2
        )
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(
            1, 2
        )
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)

        # Compute Scaled Dot-Product Attention for all heads
        x, self.attention_scores = MultiHeadAttentionBlock.attention(
            query, key, value, mask, self.dropout
        )

        # Combine heads: (B, H, L, d_k) -> (B, L, H * d_k) = (B, L, D)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        # Final linear projection
        return self.w_o(x)


class ResidualConnection(nn.Module):
    # WHAT IT DOES: Connects the input of a sublayer to its output (x + Sublayer(x)).
    # WHY WE NEED IT: Allows gradients to flow directly through the network,
    # preventing "vanishing gradients" and aiding training of deep models.
    def __init__(self, dropout: float, *args, **kwargs) -> None:
        """
        dropout: For regularization on the sublayer output.
        """
        super().__init__(*args, **kwargs)

        self.dropout = nn.Dropout(dropout)
        # LayerNormalization is applied BEFORE the sublayer function (Pre-Norm style)
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        # The operation: Add the input (x) to the result of the sublayer
        # The sublayer operation is: Dropout(Sublayer_Fn(LayerNorm(x)))
        # This is a common "Pre-Normalization" setup in modern Transformers.
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    # WHAT IT DOES: Represents one single layer of the Transformer Encoder.
    # It takes an input vector and refines it through self-attention and a feed-forward network.
    def __init__(
        self,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block

        # Each block has TWO residual connections: one for attention, one for feed-forward.
        self.residual_connections = nn.ModuleList(
            [ResidualConnection(dropout=dropout) for _ in range(2)]
        )

    def forward(self, x, src_mask):
        # 1. First Sublayer: Multi-Head Self-Attention
        # x is passed to ResidualConnection[0] along with the Attention function.
        # In self-attention, the Query, Key, and Value all come from the same input 'x'.
        x = self.residual_connections[0](
            x, lambda x: self.self_attention_block(x, x, x, src_mask)
        )
        # query, key, value , mask

        # 2. Second Sublayer: Feed-Forward Network
        # The result of Attention is passed to ResidualConnection[1] along with the FFN.
        # NOTE: The FFN call looks incorrect here: self.feed_forward_block(x, self.feed_forward_block)
        # It should just be: self.residual_connections[1](x, self.feed_forward_block)
        # Assuming the standard implementation:
        x = self.residual_connections[1](x, self.feed_forward_block)
        # x is the input, self.feed_forward_block is the function

        return x


class Encoder(nn.Module):
    # WHAT IT DOES: Stacks multiple EncoderBlocks on top of each other.
    # This forms the entire left half of the original Transformer model.
    def __init__(self, layers: nn.ModuleList, *args, **kwargs) -> None:
        """
        layers: A ModuleList containing N identical EncoderBlock instances.
        """
        super().__init__(*args, **kwargs)

        self.layers = layers
        # A final LayerNormalization is applied after the last block.
        self.norm = LayerNormalization()

    def forward(self, x, mask):
        # Pass the input (embeddings + position info) sequentially through all N layers.
        for layer in self.layers:
            x = layer(x, mask)

        # Apply final Layer Normalization and return the sequence of context vectors.
        return self.norm(x)


class DecoderBlock(nn.Module):
    # WHAT IT DOES: Represents a single layer of the Decoder, handling target sequence processing and
    # integration with the Encoder's output. It has three main stages.
    def __init__(
        self,
        cross_attention_block: MultiHeadAttentionBlock,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block

        # Decoder has THREE residual connections: Masked Self-Attention, Cross-Attention, and FFN.
        self.residual_connection = nn.ModuleList(
            [ResidualConnection(dropout=dropout) for _ in range(3)]
        )

    def forward(self, x, encoder_output, src_mask, target_mask):
        # 1. MASKED SELF-ATTENTION (Residual 0):
        # The decoder input 'x' attends to itself (x, x, x).
        # 'target_mask' (look-ahead mask) ensures attention only uses prior words, crucial for sequential generation.
        x = self.residual_connection[0](
            x, lambda x: self.self_attention_block(x, x, x, target_mask)
        )

        # 2. CROSS-ATTENTION (Residual 1):
        # Query (Q) comes from the Decoder's output ('x').
        # Key (K) and Value (V) come from the Encoder's output ('encoder_output').
        # This links the target sentence to the source sentence. 'src_mask' handles padding in the source sentence.
        # NOTE: The implementation below is a simplified representation of calling the sublayer via the residual connection.
        x = self.residual_connection[1](
            x,
            lambda x: self.cross_attention_block(
                x, encoder_output, encoder_output, src_mask
            ),
        )

        # 3. FEED-FORWARD NETWORK (Residual 2):
        # Standard two-layer FFN applied to the cross-attention output for final non-linear processing.
        x = self.residual_connection[2](x, self.feed_forward_block)

        return x


class Decoder(nn.Module):
    # WHAT IT DOES: Stacks multiple DecoderBlock instances (N layers) to form the entire Decoder half
    # of the Transformer.
    def __init__(self, layers: nn.ModuleList, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.layers = layers
        # Final Layer Normalization applied after the last block.
        self.norm = LayerNormalization()

    def forward(self, x, encoder_output, src_mask, target_mask):
        # Sequentially pass the data through all N Decoder layers.
        # The encoder output and masks are reused for every layer.
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, target_mask)

        # Apply final Layer Normalization and return the final sequence for the prediction head.
        return self.norm(x)


# Linear layer in the end of the block that takes the embeddings -> applies linear layer -> softmax -> output probabilities
class ProjectionLayer(nn.Module):
    # WHAT IT DOES: The final layer of the Transformer Decoder. It translates the context-rich
    # numerical vectors back into a probability distribution over the entire vocabulary.
    def __init__(self, d_model: int, vocab_size: int, *args, **kwargs) -> None:
        """
        d_model: The size of the input vector from the Decoder (e.g., 512).
        vocab_size: The total number of unique words/tokens the model knows (e.g., 30,000).
        """
        super().__init__(*args, **kwargs)

        # The core linear transformation:
        # Maps the complex feature space (d_model) to the vocabulary space (vocab_size).
        # This is the "word prediction" step.
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        INPUT: x is the final output of the Decoder.
               Shape: (batch, seq_len, d_model)

        OUTPUT: A tensor representing the predicted probabilities for the next word at each position.
                Shape: (batch, seq_len, vocab_size)
        """
        # 1. Linear Transformation: (batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        # The output values are called "logits."
        logits = self.proj(x)

        # 2. Log Softmax: Converts logits into log-probabilities.
        # This is a standard practice for numerical stability, especially during training.
        # dim=-1 ensures that the softmax is applied across the last dimension (the vocab_size dimension).
        # This means that the log-probabilities for all words at any given time step sum up to 1 (in probability space).
        return torch.log_softmax(logits, dim=-1)


class Transformer(nn.Module):
    # WHAT IT DOES: The main class that encapsulates the entire sequence-to-sequence model
    # (Encoder, Decoder, and Projection Head). This is the 'main switchboard' for the model.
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
        Initializes the model by accepting and storing all sub-modules.
        """
        super().__init__(*args, **kwargs)

        self.encoder = encoder
        self.decoder = decoder
        # Source (input) and Target (output) token embedding layers
        self.src_embed = src_embed
        self.target_embed = target_embed
        # Source (input) and Target (output) positional encoding layers
        self.src_pos = src_pos
        self.target_pos = target_pos
        # The final prediction layer
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        # 1. Embed and encode the source sequence (e.g., French sentence)
        # Apply Input Embedding: Convert token IDs to vectors.
        src = self.src_embed(src)
        # Apply Positional Encoding: Add word order information.
        src = self.src_pos(src)
        # Pass through the main Encoder stack.
        return self.encoder(src, src_mask)

    def decode(self, encoder_output, src_mask, target, target_mask):
        # 2. Embed and decode the target sequence (e.g., partial English sentence)
        # Apply Input Embedding: Convert target token IDs to vectors.
        target = self.target_embed(target)
        # Apply Positional Encoding: Add word order information.
        target = self.target_pos(target)
        # Pass through the main Decoder stack, using the Encoder's output for context.
        return self.decoder(target, encoder_output, src_mask, target_mask)

    def project(self, x):
        # 3. Project the final Decoder output to the vocabulary space to get word probabilities.
        return self.projection_layer(x)


def build_transformer(
    src_vocab_size: int,
    target_vocab_size: int,
    src_seq_length: int,
    target_seq_length: int,
    d_model: int = 512,  # The dimension of all sub-layers
    N: int = 6,  # Number of identical Encoder and Decoder layers
    h: int = 8,  # Number of attention heads
    droptout: float = 0.1,
    d_ff: int = 2048,  # Hidden dimension of the Feed-Forward Network
):
    # WHAT IT DOES: A factory function to instantiate all necessary components and assemble the final Transformer model.
    # This keeps the main code clean and makes it easy to change hyper-parameters.

    # 1. Create the Embedding and Positional Encoding layers
    src_embed = InputEmbedding(d_model=d_model, vocab_size=src_vocab_size)
    target_embed = InputEmbedding(d_model=d_model, vocab_size=target_vocab_size)

    src_pos = PositionalEncoding(
        d_model=d_model, seq_len=src_seq_length, dropout=droptout
    )
    target_pos = PositionalEncoding(
        d_model=d_model, seq_len=target_seq_length, dropout=droptout
    )

    # 2. Create N Encoder Blocks (Self-Attention + FFN)
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention = MultiHeadAttentionBlock(
            d_model=d_model, h=h, dropout=droptout
        )

        feed_forward_block = FeedForwardBlock(
            d_model=d_model, d_ff=d_ff, dropout=droptout
        )

        encoder_block = EncoderBlock(
            self_attention_block=encoder_self_attention,
            feed_forward_block=feed_forward_block,
            dropout=droptout,
        )

        encoder_blocks.append(encoder_block)

    # 3. Create N Decoder Blocks (Masked Self-Attention + Cross-Attention + FFN)
    decoder_blocks = []

    for _ in range(N):
        decoder_self_attention = MultiHeadAttentionBlock(
            d_model=d_model, dropout=droptout, h=h
        )

        decoder_cross_attention = MultiHeadAttentionBlock(
            d_model=d_model, dropout=droptout, h=h
        )

        decoder_feed_forward = FeedForwardBlock(
            d_model=d_model, d_ff=d_ff, dropout=droptout
        )

        decoder_block = DecoderBlock(
            self_attention_block=decoder_self_attention,
            cross_attention_block=decoder_cross_attention,
            feed_forward_block=decoder_feed_forward,
            dropout=droptout,
        )

        decoder_blocks.append(decoder_block)

    # 4. Assemble the full Encoder and Decoder stacks
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))

    # 5. Create the final Projection Layer
    projection_layer = ProjectionLayer(d_model=d_model, vocab_size=target_vocab_size)

    # 6. Build the final Transformer model
    transformer = Transformer(
        encoder=encoder,
        decoder=decoder,
        src_embed=src_embed,
        src_pos=src_pos,
        target_embed=target_embed,
        target_pos=target_pos,
        projection_layer=projection_layer,
    )

    # 7. Initialize weights for stable training (Xavier/Glorot uniform initialization)
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer
