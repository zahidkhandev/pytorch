import torch
import torch.nn as nn
from torch.utils.data import Dataset


class BilingualDataset(Dataset):
    """
    Custom PyTorch Dataset for bilingual sequence-to-sequence tasks (e.g., translation).

    Prepares source and target sequences with proper padding, special tokens, and masks
    for transformer training.
    """

    def __init__(
        self, ds, tokenizer_src, tokenizer_target, src_lang, target_lang, seq_len
    ) -> None:
        """
        Args:
            ds: Raw dataset containing translation pairs
            tokenizer_src: Tokenizer for source language
            tokenizer_target: Tokenizer for target language
            src_lang: Source language code (e.g., 'en')
            target_lang: Target language code (e.g., 'fr')
            seq_len: Maximum sequence length (sentences will be padded/truncated to this)
        """
        super().__init__()

        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_target = tokenizer_target
        self.src_lang = src_lang
        self.target_lang = target_lang
        self.seq_len = seq_len

        # Get special token IDs from the tokenizer
        # SOS (Start Of Sequence): Marks the beginning of a sequence
        self.sos_token = torch.tensor(
            [tokenizer_src.token_to_id("[SOS]")], dtype=torch.int64
        )

        # EOS (End Of Sequence): Marks the end of a sequence
        self.eos_token = torch.tensor(
            [tokenizer_src.token_to_id("[EOS]")], dtype=torch.int64
        )

        # PAD (Padding): Fills unused positions to reach seq_len
        self.pad_token = torch.tensor(
            [tokenizer_src.token_to_id("[PAD]")], dtype=torch.int64
        )

    def __len__(self):
        """Returns total number of translation pairs in dataset."""
        return len(self.ds)

    def __getitem__(self, idx):
        """
        Retrieves and processes a single translation pair at index idx.

        Returns a dictionary with:
        - encoder_input: Source sequence with SOS, EOS, and padding
        - decoder_input: Target sequence with SOS and padding (no EOS)
        - label: Target sequence with EOS and padding (shifted by 1 from decoder_input)
        - encoder_mask: Mask to ignore padding in source
        - decoder_mask: Combined padding + causal mask for target
        - src_text: Original source text
        - target_text: Original target text
        """
        # Get the translation pair from dataset
        src_target_pair = self.ds[idx]
        src_text = src_target_pair["translation"][self.src_lang]
        target_text = src_target_pair["translation"][self.target_lang]

        # Tokenize both sequences (convert text to token IDs)
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_target.encode(target_text).ids

        # Calculate how much padding we need
        # -2 for encoder: Need space for SOS and EOS tokens
        enc_num_padding = self.seq_len - len(enc_input_tokens) - 2

        # -1 for decoder input: Only SOS, no EOS (EOS goes in label)
        dec_num_padding = self.seq_len - len(dec_input_tokens) - 1

        # Check if sentence is too long for our seq_len
        if enc_num_padding < 0 or dec_num_padding < 0:
            raise ValueError("Sentence is too long")

        # BUILD ENCODER INPUT: [SOS] + tokens + [EOS] + [PAD]...[PAD]
        # Example: [SOS, 45, 23, 89, EOS, PAD, PAD, PAD]
        encoder_input = torch.cat(
            [
                self.sos_token,  # Start marker
                torch.tensor(enc_input_tokens, dtype=torch.int64),  # Actual tokens
                self.eos_token,  # End marker
                torch.tensor(
                    [self.pad_token] * enc_num_padding, dtype=torch.int64
                ),  # Padding
            ]
        )

        # BUILD DECODER INPUT: [SOS] + tokens + [PAD]...[PAD]
        # No EOS here! Decoder generates output step-by-step
        # Example: [SOS, 12, 67, 34, PAD, PAD, PAD, PAD]
        decoder_input = torch.cat(
            [
                self.sos_token,  # Start marker
                torch.tensor(dec_input_tokens, dtype=torch.int64),  # Actual tokens
                torch.tensor(
                    [self.pad_token] * dec_num_padding, dtype=torch.int64
                ),  # Padding
            ]
        )

        # BUILD LABEL: tokens + [EOS] + [PAD]...[PAD]
        # This is what decoder should predict (shifted by 1 from decoder_input)
        # When decoder sees SOS, it should predict first token
        # When decoder sees first token, it should predict second token, etc.
        # Example: [12, 67, 34, EOS, PAD, PAD, PAD, PAD]
        label = torch.cat(
            [
                torch.tensor(dec_input_tokens, dtype=torch.int64),  # Actual tokens
                self.eos_token,  # End marker
                torch.tensor(
                    [self.pad_token] * dec_num_padding, dtype=torch.int64
                ),  # Padding
            ]
        )

        # Verify all sequences have correct length
        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "encoder_input": encoder_input,  # Shape: (seq_len,)
            "decoder_input": decoder_input,  # Shape: (seq_len,)
            # ENCODER MASK: Mark which positions are NOT padding
            # (encoder_input != self.pad_token) creates boolean mask
            # .unsqueeze(0).unsqueeze(0) adds dimensions for broadcasting
            # Result shape: (1, 1, seq_len) - compatible with attention scores
            "encoder_mask": (encoder_input != self.pad_token)
            .unsqueeze(0)
            .unsqueeze(0)
            .int(),
            # DECODER MASK: Combine padding mask AND causal mask
            # Padding mask: (decoder_input != self.pad_token)
            # Causal mask: causal_mask(size) prevents looking at future positions
            # & combines both: position valid only if NOT padding AND NOT future
            # Result shape: (1, seq_len, seq_len)
            "decoder_mask": (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0)
            & causal_mask(decoder_input.size(0)),
            "label": label,  # What decoder should output
            "src_text": src_text,  # Original text for reference
            "target_text": target_text,  # Original translation for reference
        }


def causal_mask(size):
    """
    Creates a causal (look-ahead) mask for decoder self-attention.

    Prevents position i from attending to positions > i.
    This ensures autoregressive property: can only use past and current tokens.

    Args:
        size: Sequence length

    Returns:
        Boolean mask of shape (1, size, size) where:
        - True = allowed to attend
        - False = masked (ignored)

    Example for size=4:
        [[True,  False, False, False],   # Position 0 sees only itself
         [True,  True,  False, False],   # Position 1 sees 0,1
         [True,  True,  True,  False],   # Position 2 sees 0,1,2
         [True,  True,  True,  True]]    # Position 3 sees 0,1,2,3
    """
    # torch.triu creates upper triangular matrix
    # diagonal=1 means start triangle from diagonal 1 (above main diagonal)
    # This creates a matrix with 1s above diagonal, 0s on and below
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)

    # Invert: We want 0 above diagonal (can't see future), 1 on/below (can see)
    # mask == 0 converts to boolean: True where we CAN attend, False where we CAN'T
    return mask == 0
