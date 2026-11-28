"""
Checkpoint saving and loading for the Conformer training pipeline.

Saves and restores:
    - Model parameters
    - Optimizer state
    - Learning rate scheduler state
    - Current training step/epoch
    - Best validation WER
    - Configuration for reproducibility

Maintains two checkpoints:
    1. 'latest.pt'    — most recent, for resuming interrupted training
    2. 'best.pt'      — best validation WER, for final model selection
"""

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages saving and loading of training checkpoints.

    Args:
        checkpoint_dir: Directory to save checkpoints.
        save_every_n_steps: Save 'latest' checkpoint every N global steps.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        save_every_n_steps: int = 5000,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_n_steps = save_every_n_steps
        self.best_val_wer = float("inf")

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        global_step: int,
        epoch: int,
        config: dict,
        val_wer: float | None = None,
        is_best: bool = False,
        extra: dict | None = None,
    ) -> Path:
        """Save a checkpoint.

        Args:
            model: The model to save.
            optimizer: The optimizer state.
            scheduler: The LR scheduler state.
            global_step: Current global training step.
            epoch: Current epoch.
            config: Training configuration dict (for reproducibility).
            val_wer: Current validation WER (if available).
            is_best: Whether this is the best model so far.
            extra: Any additional data to save.

        Returns:
            Path to the saved checkpoint.
        """
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "config": config,
            "best_val_wer": self.best_val_wer,
        }

        if val_wer is not None:
            checkpoint["val_wer"] = val_wer

        if extra is not None:
            checkpoint.update(extra)

        # Always save as latest
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        logger.info(f"Saved latest checkpoint at step {global_step}")

        # Save as best if applicable
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            self.best_val_wer = val_wer
            logger.info(
                f"Saved best checkpoint at step {global_step} "
                f"(WER: {val_wer:.4f})"
            )
            return best_path

        return latest_path

    def should_save(self, global_step: int) -> bool:
        """Check if we should save a periodic checkpoint."""
        return (
            self.save_every_n_steps > 0
            and global_step > 0
            and global_step % self.save_every_n_steps == 0
        )

    def load(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        checkpoint_path: str | Path | None = None,
        device: torch.device | str = "cpu",
    ) -> dict:
        """Load a checkpoint.

        If checkpoint_path is None, tries to load 'latest.pt'.

        Args:
            model: Model to load state into.
            optimizer: Optimizer to restore (optional).
            scheduler: Scheduler to restore (optional).
            checkpoint_path: Specific checkpoint to load, or None for latest.
            device: Device to map tensors to.

        Returns:
            Dict with 'global_step', 'epoch', 'best_val_wer', 'config'.

        Raises:
            FileNotFoundError: If no checkpoint is found.
        """
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / "latest.pt"

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No checkpoint at {checkpoint_path}")

        logger.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint["model"])

        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])

        if scheduler is not None and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

        self.best_val_wer = checkpoint.get("best_val_wer", float("inf"))

        logger.info(
            f"Resumed from step {checkpoint['global_step']}, "
            f"epoch {checkpoint['epoch']}, "
            f"best WER: {self.best_val_wer:.4f}"
        )

        return {
            "global_step": checkpoint["global_step"],
            "epoch": checkpoint["epoch"],
            "best_val_wer": self.best_val_wer,
            "config": checkpoint.get("config", {}),
        }

    def has_checkpoint(self, checkpoint_path: str | Path | None = None) -> bool:
        """Check if a checkpoint exists."""
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / "latest.pt"
        return Path(checkpoint_path).exists()
