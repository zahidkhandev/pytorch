from pathlib import Path
from typing import Generator, cast

import torch
import torch.nn as nn
from datasets import Dataset, load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from config import get_config, get_weights_file_path
from dataset import BilingualDataset, causal_mask
from model import build_transformer

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------


def greedy_decode(
    model, source, source_mask, tokenizer_src, tokenizer_target, max_len, device
):
    sos_idx = tokenizer_target.token_to_id("[SOS]")
    eos_idx = tokenizer_target.token_to_id("[EOS]")

    encoder_output = model.encode(source, source_mask)

    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break

        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        prob = model.project(out[:, -1])

        _, next_word = torch.max(prob, dim=1)

        decoder_input = torch.concat(
            [
                decoder_input,
                torch.empty(1, 1)
                .type_as(source)
                .fill_(next_word.item())
                .to(device=device),
            ],
            dim=1,
        )

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0)


def run_validation(
    model,
    validation_ds,
    tokenizer_src,
    tokenizer_target,
    max_len,
    device,
    print_msg,
    global_state,
    writer,
    num_examples=2,
):
    model.eval()

    count = 0

    source_texts = []
    expected = []
    predicted = []

    console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1

            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            assert encoder_input.size(0) == 1, "Bath size must be 1 for validation"

            model_out = greedy_decode(
                model,
                encoder_input,
                encoder_mask,
                tokenizer_src,
                tokenizer_target,
                max_len,
                device,
            )

            source_text = batch["source_text"][0]

            target_text = batch["target_text"][0]

            model_out_text = tokenizer_target.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)

            expected.append(target_text)
            predicted.append(model_out_text)

            print_msg("-" * console_width)
            print_msg(f"SOURCE: {source_text}")
            print_msg(f"TARGET: {target_text}")

            print_msg(f"PREDICTED: {model_out_text}")

            if count == num_examples:
                break


def get_all_sentences(ds: Dataset, lang: str) -> Generator[str, None, None]:
    """
    Iterates over the dataset and yields sentences in the specific language.
    This is required by the Tokenizer library to train the vocabulary.
    """
    for item in ds:
        # We use 'cast(dict, item)' to tell the type checker that 'item' is a dictionary,
        # allowing us to access keys like "translation" without errors.
        yield cast(dict, item)["translation"][lang]


def get_or_build_tokenizer(config, ds: Dataset, lang: str) -> Tokenizer:
    """
    Checks if a tokenizer file exists for the given language.
    If it exists, it loads it. If not, it trains a new WordLevel tokenizer
    on the dataset and saves it to disk.
    """
    # Define the file path where the tokenizer will be saved
    tokenizer_path = Path(config["tokenizer_file"].format(lang))

    if not tokenizer_path.exists():
        # Initialize a WordLevel tokenizer (maps words to IDs directly)
        tokenizer = Tokenizer(WordLevel(vocab={}, unk_token="[UNK]"))

        # Set the pre-tokenizer to split by whitespace (basic splitting)
        tokenizer.pre_tokenizer = Whitespace()  # type: ignore[assignment]

        # Configure the trainer with special tokens required for the Transformer:
        # [UNK] = Unknown word, [PAD] = Padding, [SOS] = Start of Sentence, [EOS] = End of Sentence
        trainer = WordLevelTrainer(
            special_tokens=["[UNK]", "[PAD]", "[EOS]", "[SOS]"],
            min_frequency=2,  # Words must appear at least twice to be included in vocab
        )

        # Train the tokenizer using the generator function defined above
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)

        # Save the trained tokenizer JSON to disk for future use
        tokenizer.save(str(tokenizer_path))

    else:
        # Load the existing tokenizer from the file
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer


# ---------------------------------------------------------
# Main Dataset Loading Logic
# ---------------------------------------------------------


def get_dataset(config):
    """
    Downloads the dataset, splits it, builds/loads tokenizers,
    calculates statistics (max length), and returns DataLoaders.
    """

    # Load the raw dataset from Hugging Face (OPUS books translation dataset).
    # We cast to 'Dataset' to ensure strict typing knows strictly what object this is.
    ds_raw = cast(
        Dataset,
        load_dataset(
            "opus_books",
            f"{config['lang_src']}-{config['lang_target']}",
            split="train",
            streaming=False,
        ),
    )

    # Build or load tokenizers for both source and target languages
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config["lang_src"])
    tokenizer_target = get_or_build_tokenizer(config, ds_raw, config["lang_target"])

    # Split the dataset: 90% for training, 10% for validation
    split_ds = ds_raw.train_test_split(test_size=0.1, seed=42)
    train_ds_raw = split_ds["train"]
    val_ds_raw = split_ds["test"]

    # Instantiate the custom BilingualDataset class.
    # This class handles the conversion of raw text into tensor inputs (Encoder/Decoder inputs).
    train_ds = BilingualDataset(
        train_ds_raw,
        tokenizer_src=tokenizer_src,
        tokenizer_target=tokenizer_target,
        src_lang=config["lang_src"],
        target_lang=config["lang_target"],
        seq_len=config["seq_len"],
    )

    val_ds = BilingualDataset(
        val_ds_raw,
        tokenizer_src=tokenizer_src,
        tokenizer_target=tokenizer_target,
        src_lang=config["lang_src"],
        target_lang=config["lang_target"],
        seq_len=config["seq_len"],
    )

    # -----------------------------------------------
    # Statistics Calculation
    # -----------------------------------------------
    # We loop through the entire raw dataset once to find the longest sentence.
    # This helps us decide if our chosen 'seq_len' (sequence length) is sufficient.
    max_len_src = 0
    max_len_tgt = 0

    for item in ds_raw:
        # Cast item to dict to allow dictionary-style access
        item_data = cast(dict, item)

        # Encode the sentences to get their ID lists
        src_ids = tokenizer_src.encode(item_data["translation"][config["lang_src"]]).ids
        tgt_ids = tokenizer_target.encode(
            item_data["translation"][config["lang_target"]]
        ).ids

        # Update maximum lengths found so far
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f"Max length of source sentence: {max_len_src}")
    print(f"Max length of target sentence: {max_len_tgt}")

    # Create PyTorch DataLoaders.
    # Train loader is shuffled for better training.
    # Validation loader processes 1 item at a time for simpler inference checking.
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)

    return train_loader, val_loader, tokenizer_src, tokenizer_target


def get_model(config, vocab_src_len, vocab_target_len):
    """
    Initializes and builds the Transformer model.

    Args:
        config (dict): Configuration dictionary containing model parameters.
        vocab_src_len (int): Size of the source vocabulary.
        vocab_target_len (int): Size of the target vocabulary.

    Returns:
        torch.nn.Module: The initialized Transformer model.
    """
    # Create the Transformer model instance
    model = build_transformer(
        vocab_src_len,  # Source vocabulary size
        vocab_target_len,  # Target vocabulary size
        config["seq_len"],  # Max sequence length for encoder
        config["seq_len"],  # Max sequence length for decoder
        config["d_model"],  # Dimension of the embedding and model
    )
    return model


def train_model(config):
    """
    Main function to train the Transformer model.

    Args:
        config (dict): Configuration dictionary with all training parameters.
    """
    # Define the device (CUDA or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model folder if it doesn't exist
    Path(config["model_folder"]).mkdir(parents=True, exist_ok=True)

    # Get data loaders and tokenizers
    train_loader, val_loader, tokenizer_src, tokenizer_target = get_dataset(config=config)

    # Initialize the model and move it to the selected device
    model = get_model(
        config=config,
        vocab_src_len=tokenizer_src.get_vocab_size(),
        vocab_target_len=tokenizer_target.get_vocab_size(),
    ).to(device=device)

    # Initialize TensorBoard writer for logging training metrics
    writer = SummaryWriter(config["experiment_name"])

    # Initialize the Adam optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], eps=1e-9)

    initial_epoch = 0
    global_step = 0

    # Load pre-trained weights if 'preload' is specified in config
    if config["preload"]:
        model_filename = get_weights_file_path(config=config, epoch=config["preload"])
        print(f"Preloading model {model_filename}")

        state = torch.load(model_filename)
        # Continue training from the epoch after the preloaded one
        initial_epoch = state["epoch"] + 1
        # Load optimizer state to maintain momentum/learning rate schedule
        optimizer.load_state_dict(state["optimizer_state_dict"])
        # Restore global step counter
        global_step = state["global_step"]

    # Define the loss function: Cross Entropy with label smoothing
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer_src.token_to_id(
            "[PAD]"
        ),  # Ignore padding tokens in loss calculation
        label_smoothing=0.1,  # Apply label smoothing for better generalization
    ).to(device=device)

    # Main training loop
    for epoch in range(initial_epoch, config["num_epochs"]):
        # Iterate over the training data, with a progress bar
        batch_iterator = tqdm(train_loader, desc=f"Processing epoch {epoch:02d}")

        for batch in batch_iterator:
            model.train()  # Set model to training mode
            # Move all batch tensors to the selected device
            encoder_input = batch["encoder_input"].to(device)  # Source sequence
            decoder_input = batch["decoder_input"].to(
                device
            )  # Target sequence (shifted right)
            encoder_mask = batch["encoder_mask"].to(device)  # Mask for encoder padding
            decoder_mask = batch["decoder_mask"].to(
                device
            )  # Mask for decoder padding and look-ahead

            # Run the tensors through the transformer
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(
                encoder_output, encoder_mask, decoder_input, decoder_mask
            )

            # Project decoder output to vocabulary size
            projection_output = model.project(decoder_output)

            # True labels for loss calculation
            label = batch["label"].to(device)

            # Calculate the loss: flatten and reshape for CrossEntropyLoss
            loss = loss_fn(
                projection_output.view(
                    -1, tokenizer_target.get_vocab_size()
                ),  # Reshape for loss (Batch*Seq_len, Vocab_size)
                label.view(-1),  # Reshape labels (Batch*Seq_len)
            )

            # Update progress bar with current loss
            # FIX: The original code had a syntax error here. It requires a dictionary.
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            # Log loss value on TensorBoard
            writer.add_scalar("train_loss", loss.item(), global_step=global_step)
            writer.flush()

            # Backpropagation
            loss.backward()

            # Update model parameters
            optimizer.step()

            # Clear gradients for the next iteration
            optimizer.zero_grad()

            # Increment global step counter
            global_step += 1

        # Validation step
        run_validation(
            model=model,
            validation_ds=val_loader,
            tokenizer_src=tokenizer_src,
            tokenizer_target=tokenizer_target,
            device=device,
            print_msg=lambda msg: batch_iterator.write(msg),
            global_state=global_step,
            writer=writer,
            max_len=config["seq_len"],
        )

        # Save the model weights after each epoch
        model_filename = get_weights_file_path(config, f"{epoch:02d}")

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),  # Save optimizer state
                "global_step": global_step,
            },
            model_filename,
        )


if __name__ == "__main__":
    # Get configuration settings (e.g., from a YAML file or args)
    config = get_config()

    # Start the training process
    train_model(config=config)
