#!/usr/bin/env python3
"""
Entry point for Conformer Small RNN-Transducer training.

Uses Student 1's data pipeline, Student 2's model, and Student 3's trainer.

Usage:
    # Check configs load correctly
    python scripts/train.py --config-dir configs --check

    # Train with real data (requires Student 1's pipeline)
    python scripts/train.py --config-dir configs

    # Train with dummy data for integration testing
    python scripts/train.py --config-dir configs --dummy

    # Resume from checkpoint
    python scripts/train.py --config-dir configs --resume outputs/checkpoints/latest.pt
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conformer_asr.config import load_all
from conformer_asr.models.conformer import ConformerTransducer
from conformer_asr.training.trainer import Trainer

logger = logging.getLogger(__name__)


def make_dummy_loaders(batch_size: int = 2, vocab_size: int = 128):
    """Create dummy data loaders for integration testing.

    Returns train_loader and val_loader that produce batches matching
    Student 1's collate_fn interface:
        features, feature_lengths, tokens, token_lengths, transcripts, utterance_ids
    """

    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples: int = 20):
            self.num_samples = num_samples

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            # Random audio-length between 100 and 300 frames
            T = torch.randint(100, 300, (1,)).item()
            # Random transcript length between 5 and 20 tokens
            U = torch.randint(5, 20, (1,)).item()

            return {
                "features": torch.randn(T, 80),
                "feature_lengths": torch.tensor(T),
                # Tokens must be > 0 (blank_id=0 must not appear in targets)
                "tokens": torch.randint(1, vocab_size, (U,)),
                "token_lengths": torch.tensor(U),
                "transcripts": f"dummy transcript {idx}",
                "utterance_ids": f"utt-{idx:04d}",
            }

    def collate_fn(samples):
        """Pad and collate samples to match Student 1's output format."""
        batch_features = []
        batch_tokens = []
        feature_lengths = []
        token_lengths = []
        transcripts = []
        utterance_ids = []

        max_T = max(s["features"].shape[0] for s in samples)
        max_U = max(s["tokens"].shape[0] for s in samples)

        for s in samples:
            T = s["features"].shape[0]
            U = s["tokens"].shape[0]

            # Pad features
            padded_feat = torch.zeros(max_T, 80)
            padded_feat[:T] = s["features"]
            batch_features.append(padded_feat)

            # Pad tokens
            padded_tok = torch.zeros(max_U, dtype=torch.long)
            padded_tok[:U] = s["tokens"]
            batch_tokens.append(padded_tok)

            feature_lengths.append(s["feature_lengths"])
            token_lengths.append(s["token_lengths"])
            transcripts.append(s["transcripts"])
            utterance_ids.append(s["utterance_ids"])

        return {
            "features": torch.stack(batch_features),
            "feature_lengths": torch.stack(feature_lengths),
            "tokens": torch.stack(batch_tokens),
            "token_lengths": torch.stack(token_lengths),
            "transcripts": transcripts,
            "utterance_ids": utterance_ids,
        }

    train_ds = DummyDataset(num_samples=20)
    val_ds = DummyDataset(num_samples=6)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-dir", default="configs", help="Directory containing YAML configs"
    )
    parser.add_argument(
        "--check", action="store_true", help="Load configs and exit"
    )
    parser.add_argument(
        "--dummy", action="store_true",
        help="Use dummy data loaders for integration testing"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )
    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Load all configs ---
    configs = load_all(args.config_dir)
    data_config = configs["data"]
    model_config = configs["model"]
    training_config = configs["training"]

    if args.check:
        print("Configuration files loaded:", ", ".join(configs.keys()))
        print(f"  Model: encoder_dim={model_config.get('encoder_dim')}, "
              f"num_blocks={model_config.get('num_blocks')}")
        print(f"  Training: batch_size={training_config.get('batch_size')}, "
              f"warmup_steps={training_config.get('warmup_steps')}")
        print(f"  Data: pilot_train_splits={data_config.get('pilot_train_splits')}")
        return

    # --- Determine vocab_size and blank_id ---
    # blank_id defaults to 0 (data.yaml has null, needs Student 1 to resolve)
    blank_id = data_config.get("blank_id")
    if blank_id is None:
        blank_id = 0
        logger.warning(
            "blank_id is null in data.yaml, defaulting to 0. "
            "Student 1 should set this in data.yaml."
        )

    # For dummy mode, use a fixed vocab size; for real data,
    # the tokenizer determines this
    if args.dummy:
        vocab_size = 128
    else:
        # In production, this would come from the tokenizer
        # For now, use a reasonable default for SentencePiece
        vocab_size = training_config.get("vocab_size", 1024)
        logger.info(f"Using vocab_size={vocab_size}")

    # --- Build model ---
    logger.info("Building ConformerTransducer model...")
    model = ConformerTransducer.from_config(
        config=model_config,
        vocab_size=vocab_size,
        blank_id=blank_id,
    )
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")

    # --- Build data loaders ---
    device = training_config.get("device", "cuda")
    batch_size = training_config.get("batch_size", 4)

    if args.dummy:
        logger.info("Using DUMMY data loaders for integration testing.")
        train_loader, val_loader = make_dummy_loaders(
            batch_size=batch_size, vocab_size=vocab_size
        )
    else:
        # Real data loaders from Student 1
        # Once Student 1's pipeline is complete, uncomment:
        # from conformer_asr.data import create_dataloader
        # train_loader = create_dataloader(data_config, split="train", ...)
        # val_loader = create_dataloader(data_config, split="dev", ...)
        from conformer_asr.data import create_dataloader
        repo_root = Path(args.config_dir).resolve().parent
        train_loader = create_dataloader(
            data_config["pilot_train_splits"],
            data_cfg=data_config,
            train=True,
            repo_root=repo_root,
            seed=training_config.get("seed", 42),
        )
        # Use train-clean-100 for validation too if dev-clean isn't downloaded
        dev_splits = data_config["dev_splits"][:1]  # ["dev-clean"]
        try:
            val_loader = create_dataloader(
                dev_splits, data_cfg=data_config, train=False, repo_root=repo_root,
            )
        except FileNotFoundError:
            logger.warning("dev-clean not found, using train-clean-100 subset for validation")
            val_loader = create_dataloader(
                data_config["pilot_train_splits"], data_cfg=data_config, train=False, repo_root=repo_root,
            )
        vocab_size = train_loader.dataset.tokenizer.vocab_size
        logger.info(f"Loaded {len(train_loader.dataset)} train, "
                    f"{len(val_loader.dataset)} val utterances, vocab={vocab_size}")

    # --- Merge encoder_dim into training config for scheduler ---
    encoder_dim = model_config.get("encoder_dim", 144)
    training_config["blank_id"] = blank_id

    # --- Build trainer ---
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        encoder_dim=encoder_dim,
        tokenizer=None,  # Will be set once Student 1's tokenizer is ready
        device=device if torch.cuda.is_available() or device == "cpu" else "cpu",
    )

    # --- Resume if requested ---
    if args.resume:
        trainer.resume(args.resume)
    elif training_config.get("resume"):
        trainer.resume(training_config["resume"])

    # --- Train ---
    logger.info("Starting training...")
    trainer.train()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
