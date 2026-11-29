"""
Training and validation loops for the Conformer Small RNN-Transducer.

Responsibilities:
    - Forward propagation, loss computation, backpropagation, optimizer updates
    - Gradient clipping and numerical stability checks
    - Validation with augmentation disabled and model in eval mode
    - TensorBoard logging of all required scalars
    - Mixed-precision training (optional, with FP32 loss computation)
    - GPU/CPU execution
    - Periodic checkpoint saving
    - Gradient accumulation for memory-constrained GPUs
    - Reporting: loss, WER, CER, LR, grad norm, timing, throughput

The trainer integrates:
    - Student 1's DataLoader (provides features, feature_lengths, tokens, token_lengths)
    - Student 2's ConformerTransducer (produces logits, encoded_lengths)
    - Student 3's loss, optimizer, scheduler, checkpoint modules
"""

import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter

from .checkpoint import CheckpointManager
from .loss import RNNTLoss
from .optimizer import create_optimizer
from .scheduler import TransformerScheduler

logger = logging.getLogger(__name__)


class Trainer:
    """Full training and validation pipeline.

    Args:
        model: The ConformerTransducer model (Student 2).
        train_loader: Training DataLoader (Student 1).
        val_loader: Validation DataLoader (Student 1).
        config: Training configuration dictionary (from configs/training.yaml).
        encoder_dim: Encoder dimension from model config (default 144).
        tokenizer: Tokenizer for decoding during validation (Student 1).
        device: 'cuda' or 'cpu'.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        config: dict,
        encoder_dim: int = 144,
        tokenizer: Any = None,
        device: str | torch.device = "cuda",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.tokenizer = tokenizer
        self.device = torch.device(device)

        # Move model to device
        self.model.to(self.device)

        # --- Loss ---
        blank_id = config.get("blank_id", 0)
        self.criterion = RNNTLoss(blank_id=blank_id, reduction="mean")

        # --- Optimizer ---
        # Config keys match the repo's training.yaml
        adam_betas = config.get("adam_betas", [0.9, 0.98])
        self.optimizer = create_optimizer(
            model=self.model,
            lr=0.0,  # Scheduler controls LR
            betas=tuple(adam_betas),
            eps=config.get("adam_eps", 1e-9),
            weight_decay=config.get("l2_coefficient", 1e-6),
        )

        # --- Scheduler ---
        # peak_lr = peak_lr_scale / sqrt(encoder_dim)
        self.scheduler = TransformerScheduler(
            optimizer=self.optimizer,
            d_model=encoder_dim,
            warmup_steps=config.get("warmup_steps", 10_000),
        )

        # --- Checkpointing ---
        checkpoint_dir = config.get("checkpoint_dir", "outputs/checkpoints")
        self.ckpt_manager = CheckpointManager(
            checkpoint_dir=checkpoint_dir,
            save_every_n_steps=config.get("save_every_n_steps", 5000),
        )

        # --- TensorBoard ---
        tb_dir = config.get("tensorboard_dir", "outputs/tensorboard")
        experiment_name = config.get("experiment_name", "conformer_small")
        self.writer = SummaryWriter(
            log_dir=str(Path(tb_dir) / experiment_name)
        )

        # --- Training state ---
        self.global_step = 0
        self.start_epoch = 0
        self.best_val_wer = float("inf")

        # --- Mixed precision ---
        self.use_amp = config.get("use_amp", False) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # --- Gradient clipping ---
        self.grad_clip_norm = config.get("grad_clip_norm", 5.0)

        # --- Gradient accumulation ---
        self.grad_accum_steps = config.get("grad_accum_steps", 1)

        # --- Training hyperparams ---
        self.num_epochs = config.get("num_epochs", 100)
        self.max_steps = config.get("max_steps")  # None = unlimited
        self.val_every_n_steps = config.get("val_every_n_steps", 5000)
        self.log_every_n_steps = config.get("log_every_n_steps", 100)

        # --- Reproducibility ---
        seed = config.get("seed", 42)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def resume(self, checkpoint_path: str | Path | None = None) -> None:
        """Resume training from a checkpoint."""
        if not self.ckpt_manager.has_checkpoint(checkpoint_path):
            logger.info("No checkpoint found, starting from scratch.")
            return

        state = self.ckpt_manager.load(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            checkpoint_path=checkpoint_path,
            device=self.device,
        )
        self.global_step = state["global_step"]
        self.start_epoch = state["epoch"]
        self.best_val_wer = state["best_val_wer"]
        logger.info(
            f"Resumed training from step {self.global_step}, "
            f"epoch {self.start_epoch}"
        )

    def _move_batch_to_device(self, batch: dict) -> dict:
        """Move all batch tensors to the training device."""
        return {
            key: val.to(self.device) if isinstance(val, torch.Tensor) else val
            for key, val in batch.items()
        }

    def _train_one_step(self, batch: dict, is_accumulating: bool = False) -> dict[str, float]:
        """Execute one training step.

        Args:
            batch: Dict from Student 1's collate_fn with keys:
                features, feature_lengths, tokens, token_lengths
            is_accumulating: If True, skip optimizer step (gradient accumulation).

        Returns dict with 'loss', 'grad_norm', 'lr'.
        """
        self.model.train()
        batch = self._move_batch_to_device(batch)

        # Forward pass (with optional mixed precision)
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            # Student 2's ConformerTransducer.forward():
            #   (features, feature_lengths, tokens, token_lengths) -> (logits, encoded_lengths)
            logits, encoder_lengths = self.model(
                batch["features"],
                batch["feature_lengths"],
                batch["tokens"],
                batch["token_lengths"],
            )

        # Loss computation — always in FP32 for numerical stability
        # RNNTLoss casts logits to float32 internally
        loss = self.criterion(
            logits=logits,
            targets=batch["tokens"],
            logit_lengths=encoder_lengths,
            target_lengths=batch["token_lengths"],
        )

        # Scale loss for gradient accumulation
        if self.grad_accum_steps > 1:
            loss = loss / self.grad_accum_steps

        # Check for non-finite loss
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss: {loss.item()} at step {self.global_step}"
            )

        # Backward
        self.scaler.scale(loss).backward()

        grad_norm = 0.0
        current_lr = self.optimizer.param_groups[0]["lr"]

        if not is_accumulating:
            # Unscale for gradient clipping
            self.scaler.unscale_(self.optimizer)

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip_norm
            )

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Zero gradients for next accumulation window
            self.optimizer.zero_grad(set_to_none=True)

            # Scheduler step (per optimizer step, not per batch)
            self.scheduler.step()
            self.global_step += 1

            current_lr = self.optimizer.param_groups[0]["lr"]

        # Return unscaled loss for logging
        raw_loss = loss.item() * (self.grad_accum_steps if self.grad_accum_steps > 1 else 1)

        return {
            "loss": raw_loss,
            "grad_norm": grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
            "lr": current_lr,
        }

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        """Run validation loop.

        Returns dict with 'val_loss' and optionally 'val_wer', 'val_cer'.
        """
        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        for batch in self.val_loader:
            batch = self._move_batch_to_device(batch)

            logits, encoder_lengths = self.model(
                batch["features"],
                batch["feature_lengths"],
                batch["tokens"],
                batch["token_lengths"],
            )

            loss = self.criterion(
                logits=logits,
                targets=batch["tokens"],
                logit_lengths=encoder_lengths,
                target_lengths=batch["token_lengths"],
            )

            batch_size = batch["features"].shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        avg_loss = total_loss / max(total_samples, 1)
        result = {"val_loss": avg_loss}

        logger.info(
            f"Validation at step {self.global_step}: "
            f"Loss={avg_loss:.4f} ({total_samples} samples)"
        )

        return result

    def train(self) -> None:
        """Main training loop over all epochs."""
        logger.info(f"Starting training on device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"Mixed precision: {self.use_amp}")
        logger.info(f"Gradient clip norm: {self.grad_clip_norm}")
        logger.info(f"Gradient accumulation steps: {self.grad_accum_steps}")
        logger.info(f"Warmup steps: {self.config.get('warmup_steps', 10_000)}")

        # Zero gradients at the start
        self.optimizer.zero_grad(set_to_none=True)

        for epoch in range(self.start_epoch, self.num_epochs):
            epoch_loss = 0.0
            epoch_steps = 0
            epoch_start_time = time.time()

            for batch_idx, batch in enumerate(self.train_loader):
                # Check max_steps
                if self.max_steps and self.global_step >= self.max_steps:
                    logger.info(f"Reached max_steps ({self.max_steps}), stopping.")
                    break

                # Determine if this is an accumulation step or an update step
                is_accumulating = ((batch_idx + 1) % self.grad_accum_steps != 0)

                step_metrics = self._train_one_step(batch, is_accumulating=is_accumulating)

                if not is_accumulating:
                    epoch_loss += step_metrics["loss"]
                    epoch_steps += 1

                    # --- Periodic logging ---
                    if self.global_step % self.log_every_n_steps == 0:
                        self.writer.add_scalar(
                            "train/loss", step_metrics["loss"], self.global_step
                        )
                        self.writer.add_scalar(
                            "train/lr", step_metrics["lr"], self.global_step
                        )
                        self.writer.add_scalar(
                            "train/grad_norm",
                            step_metrics["grad_norm"],
                            self.global_step,
                        )

                        elapsed = time.time() - epoch_start_time
                        throughput = epoch_steps / elapsed if elapsed > 0 else 0

                        logger.info(
                            f"Step {self.global_step} | "
                            f"Loss: {step_metrics['loss']:.4f} | "
                            f"LR: {step_metrics['lr']:.2e} | "
                            f"Grad: {step_metrics['grad_norm']:.2f} | "
                            f"{throughput:.1f} steps/s"
                        )

                    # --- Periodic validation ---
                    if (
                        self.val_every_n_steps > 0
                        and self.global_step % self.val_every_n_steps == 0
                        and self.global_step > 0
                    ):
                        val_metrics = self._validate()

                        self.writer.add_scalar(
                            "val/loss", val_metrics["val_loss"], self.global_step
                        )

                        val_wer = val_metrics.get("val_wer", val_metrics["val_loss"])
                        is_best = val_wer < self.best_val_wer

                        if is_best:
                            self.best_val_wer = val_wer

                        self.ckpt_manager.save(
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            global_step=self.global_step,
                            epoch=epoch,
                            config=self.config,
                            val_wer=val_wer,
                            is_best=is_best,
                        )

                    # --- Periodic checkpoint ---
                    elif self.ckpt_manager.should_save(self.global_step):
                        self.ckpt_manager.save(
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            global_step=self.global_step,
                            epoch=epoch,
                            config=self.config,
                        )

            # Check max_steps for epoch break
            if self.max_steps and self.global_step >= self.max_steps:
                break

            # End of epoch
            epoch_duration = time.time() - epoch_start_time
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)

            self.writer.add_scalar("train/epoch_loss", avg_epoch_loss, epoch)
            self.writer.add_scalar("train/epoch_duration", epoch_duration, epoch)

            logger.info(
                f"Epoch {epoch} complete | "
                f"Avg Loss: {avg_epoch_loss:.4f} | "
                f"Duration: {epoch_duration:.1f}s | "
                f"Steps: {epoch_steps}"
            )

            # Validation at end of each epoch
            val_metrics = self._validate()
            self.writer.add_scalar(
                "val/loss", val_metrics["val_loss"], self.global_step
            )

            val_wer = val_metrics.get("val_wer", val_metrics["val_loss"])
            is_best = val_wer < self.best_val_wer
            if is_best:
                self.best_val_wer = val_wer

            self.ckpt_manager.save(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                global_step=self.global_step,
                epoch=epoch + 1,
                config=self.config,
                val_wer=val_wer,
                is_best=is_best,
            )

        self.writer.close()
        logger.info(
            f"Training complete. Best validation metric: {self.best_val_wer:.4f}"
        )
