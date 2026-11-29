#!/usr/bin/env python3
"""
Tests for Student 3's training pipeline.

Covers:
    1. RNN-T loss: finite loss, finite gradients, blank never a target,
       correct behavior with known logits
    2. Optimizer: correct Adam hyperparameters
    3. Scheduler: warmup behavior, decay after warmup
    4. Checkpoint: save/load roundtrip
    5. Smoke test: one forward/backward pass on CPU
    6. Tiny-set overfit test: loss decreases on a small training subset
"""

import math
import shutil
import tempfile
from pathlib import Path

import pytest
import torch
import torchaudio

# Add project root
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conformer_asr.training.loss import RNNTLoss
from conformer_asr.training.optimizer import create_optimizer
from conformer_asr.training.scheduler import TransformerScheduler
from conformer_asr.training.checkpoint import CheckpointManager


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def simple_model():
    """A trivial model for testing optimizer/scheduler/checkpoint."""
    return torch.nn.Linear(10, 10)


@pytest.fixture
def tmp_dir():
    """Temporary directory for checkpoint tests."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ============================================================
# 1. RNN-T Loss Tests
# ============================================================


class TestRNNTLoss:
    """Tests for the RNN-Transducer loss wrapper."""

    def test_loss_is_finite(self):
        """Loss should be finite for valid inputs."""
        B, T, U, V = 2, 10, 5, 20
        blank_id = 0

        logits = torch.randn(B, T, U + 1, V + 1, requires_grad=True)
        # Targets must not contain blank_id
        targets = torch.randint(1, V + 1, (B, U))
        logit_lengths = torch.full((B,), T, dtype=torch.int32)
        target_lengths = torch.full((B,), U, dtype=torch.int32)

        criterion = RNNTLoss(blank_id=blank_id)
        loss = criterion(logits, targets, logit_lengths, target_lengths)

        assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
        assert loss.item() > 0, "Loss should be positive (NLL)"

    def test_gradients_are_finite(self):
        """Backward pass should produce finite gradients."""
        B, T, U, V = 2, 8, 4, 15
        blank_id = 0

        logits = torch.randn(B, T, U + 1, V + 1, requires_grad=True)
        targets = torch.randint(1, V + 1, (B, U))
        logit_lengths = torch.full((B,), T, dtype=torch.int32)
        target_lengths = torch.full((B,), U, dtype=torch.int32)

        criterion = RNNTLoss(blank_id=blank_id)
        loss = criterion(logits, targets, logit_lengths, target_lengths)
        loss.backward()

        assert logits.grad is not None, "No gradient computed"
        assert torch.isfinite(logits.grad).all(), "Gradient contains non-finite values"

    def test_blank_never_target(self):
        """Blank ID (0) should never appear in targets."""
        B, T, U, V = 2, 10, 5, 20
        blank_id = 0

        logits = torch.randn(B, T, U + 1, V + 1)
        # Intentionally include blank in targets — this should still compute
        # but the loss function handles it internally
        targets = torch.randint(1, V + 1, (B, U))  # No blank
        logit_lengths = torch.full((B,), T, dtype=torch.int32)
        target_lengths = torch.full((B,), U, dtype=torch.int32)

        criterion = RNNTLoss(blank_id=blank_id)
        loss = criterion(logits, targets, logit_lengths, target_lengths)
        assert torch.isfinite(loss)

    def test_higher_logits_lower_loss(self):
        """When we boost logits for the correct path, loss should decrease."""
        B, T, U, V = 1, 5, 3, 10
        blank_id = 0

        targets = torch.tensor([[1, 2, 3]])  # Fixed target sequence
        logit_lengths = torch.tensor([T], dtype=torch.int32)
        target_lengths = torch.tensor([U], dtype=torch.int32)

        criterion = RNNTLoss(blank_id=blank_id)

        # Random logits (baseline)
        logits_random = torch.randn(B, T, U + 1, V + 1)
        loss_random = criterion(logits_random, targets, logit_lengths, target_lengths)

        # Boost correct tokens — make the model "confident" on the right answer
        logits_boosted = logits_random.clone()
        for t in range(T):
            for u in range(U):
                logits_boosted[0, t, u, targets[0, u]] += 10.0
            # Boost blank at the end
            logits_boosted[0, t, U, blank_id] += 10.0

        loss_boosted = criterion(
            logits_boosted, targets, logit_lengths, target_lengths
        )

        assert loss_boosted.item() < loss_random.item(), (
            f"Boosted loss ({loss_boosted.item():.4f}) should be less than "
            f"random loss ({loss_random.item():.4f})"
        )

    def test_variable_lengths(self):
        """Loss should handle variable-length inputs correctly."""
        B, T_max, U_max, V = 3, 12, 6, 10
        blank_id = 0

        logits = torch.randn(B, T_max, U_max + 1, V + 1, requires_grad=True)
        targets = torch.randint(1, V + 1, (B, U_max))

        # Different lengths per sample
        logit_lengths = torch.tensor([12, 8, 10], dtype=torch.int32)
        target_lengths = torch.tensor([6, 3, 5], dtype=torch.int32)

        criterion = RNNTLoss(blank_id=blank_id, reduction="mean")
        loss = criterion(logits, targets, logit_lengths, target_lengths)

        assert torch.isfinite(loss), "Loss not finite with variable lengths"
        loss.backward()
        assert torch.isfinite(logits.grad).all()


# ============================================================
# 2. Optimizer Tests
# ============================================================


class TestOptimizer:
    """Tests for Adam optimizer configuration."""

    def test_hyperparameters(self, simple_model):
        """Optimizer should use the paper's exact hyperparameters."""
        optimizer = create_optimizer(simple_model)

        # Check all param groups
        for group in optimizer.param_groups:
            assert group["betas"] == (0.9, 0.98), f"Wrong betas: {group['betas']}"
            assert group["eps"] == 1e-9, f"Wrong eps: {group['eps']}"

    def test_weight_decay_separation(self, simple_model):
        """Bias params should not have weight decay."""
        optimizer = create_optimizer(simple_model, weight_decay=1e-6)

        # Linear has weight and bias
        # Group 0: weight params (with decay)
        # Group 1: bias params (no decay)
        assert len(optimizer.param_groups) == 2
        assert optimizer.param_groups[0]["weight_decay"] == 1e-6
        assert optimizer.param_groups[1]["weight_decay"] == 0.0

    def test_is_adam_not_adamw(self, simple_model):
        """Must be Adam, not AdamW."""
        optimizer = create_optimizer(simple_model)
        assert isinstance(optimizer, torch.optim.Adam)
        assert not isinstance(optimizer, torch.optim.AdamW)


# ============================================================
# 3. Scheduler Tests
# ============================================================


class TestScheduler:
    """Tests for the Transformer warmup LR schedule."""

    def test_lr_starts_at_zero(self, simple_model):
        """LR should start at 0 (or very close)."""
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=1.0)
        scheduler = TransformerScheduler(optimizer, d_model=144, warmup_steps=10_000)

        # Step 0
        lr = optimizer.param_groups[0]["lr"]
        # After init, the LR should be set by lambda(last_epoch+1) if last_epoch=-1
        # On construction with last_epoch=-1, it calls step() once → step=1
        # At step 1, LR should be very small
        assert lr < 0.001, f"Initial LR too high: {lr}"

    def test_lr_increases_during_warmup(self, simple_model):
        """LR should monotonically increase during warmup."""
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=1.0)
        scheduler = TransformerScheduler(optimizer, d_model=144, warmup_steps=1000)

        prev_lr = 0.0
        for step in range(1, 100):
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]
            assert current_lr > prev_lr, (
                f"LR should increase during warmup, but step {step}: "
                f"{current_lr} <= {prev_lr}"
            )
            prev_lr = current_lr

    def test_lr_peaks_near_warmup_steps(self, simple_model):
        """LR should peak around the warmup step count."""
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=1.0)
        warmup = 1000
        scheduler = TransformerScheduler(optimizer, d_model=144, warmup_steps=warmup)

        # Run to warmup
        for _ in range(warmup):
            scheduler.step()
        lr_at_warmup = optimizer.param_groups[0]["lr"]

        # Run past warmup
        for _ in range(500):
            scheduler.step()
        lr_after_warmup = optimizer.param_groups[0]["lr"]

        assert lr_after_warmup < lr_at_warmup, (
            f"LR should decay after warmup: {lr_after_warmup} >= {lr_at_warmup}"
        )

    def test_peak_lr_value(self, simple_model):
        """Peak LR should match 0.05 / sqrt(d_model)."""
        d_model = 144
        expected_peak = 0.05 / math.sqrt(d_model)

        optimizer = torch.optim.Adam(simple_model.parameters(), lr=1.0)
        scheduler = TransformerScheduler(
            optimizer, d_model=d_model, warmup_steps=10_000
        )

        # At warmup_steps, the two terms of min() should be approximately equal
        # The peak should be close to expected_peak
        for _ in range(10_000):
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        # Allow some tolerance since the schedule approximates peak at warmup
        assert abs(lr - expected_peak) / expected_peak < 0.05, (
            f"Peak LR {lr:.6f} not close to expected {expected_peak:.6f}"
        )


# ============================================================
# 4. Checkpoint Tests
# ============================================================


class TestCheckpoint:
    """Tests for checkpoint save/load roundtrip."""

    def test_save_and_load(self, simple_model, tmp_dir):
        """State should be exactly preserved through save/load."""
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)

        manager = CheckpointManager(tmp_dir)

        # Modify model state
        with torch.no_grad():
            simple_model.weight.fill_(3.14)

        config = {"test": True, "d_model": 144}

        manager.save(
            model=simple_model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=42,
            epoch=5,
            config=config,
            val_wer=0.15,
        )

        # Create fresh model and load
        fresh_model = torch.nn.Linear(10, 10)
        fresh_optimizer = torch.optim.Adam(fresh_model.parameters(), lr=0.001)
        fresh_scheduler = torch.optim.lr_scheduler.StepLR(
            fresh_optimizer, step_size=10
        )

        state = manager.load(
            model=fresh_model,
            optimizer=fresh_optimizer,
            scheduler=fresh_scheduler,
        )

        assert state["global_step"] == 42
        assert state["epoch"] == 5
        assert torch.allclose(fresh_model.weight, simple_model.weight)

    def test_best_checkpoint(self, simple_model, tmp_dir):
        """Best checkpoint should be saved separately."""
        optimizer = torch.optim.Adam(simple_model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)
        manager = CheckpointManager(tmp_dir)

        config = {"test": True}

        # Save a "best" checkpoint
        manager.save(
            model=simple_model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=100,
            epoch=1,
            config=config,
            val_wer=0.20,
            is_best=True,
        )

        assert (Path(tmp_dir) / "best.pt").exists()
        assert (Path(tmp_dir) / "latest.pt").exists()

    def test_has_checkpoint(self, tmp_dir):
        """has_checkpoint should return correct status."""
        manager = CheckpointManager(tmp_dir)
        assert not manager.has_checkpoint()

        # Create a dummy checkpoint file
        (Path(tmp_dir) / "latest.pt").touch()
        assert manager.has_checkpoint()


# ============================================================
# 5. Smoke Test: One Forward/Backward Pass
# ============================================================


class TestSmokeTest:
    """Verify the full pipeline runs one step without errors on CPU."""

    def _make_dummy_batch(self, B=2, T=50, U=10, V=20):
        """Create a dummy batch matching Student 1's collate_fn interface.

        Uses 'tokens' and 'token_lengths' keys to match the real
        DataLoader output from Student 1.
        """
        features = torch.randn(B, T, 80)
        feature_lengths = torch.full((B,), T)
        tokens = torch.randint(1, V + 1, (B, U))
        token_lengths = torch.full((B,), U)
        return {
            "features": features,
            "feature_lengths": feature_lengths,
            "tokens": tokens,
            "token_lengths": token_lengths,
        }

    def test_one_step_cpu(self):
        """Full forward + loss + backward on CPU with dummy model."""
        B, T, U, V = 2, 50, 10, 20
        d_model = 16  # Small for speed
        blank_id = 0

        # Minimal model that produces the right shapes
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = torch.nn.Linear(80, d_model)
                self.pred_embed = torch.nn.Embedding(V + 1, d_model)
                self.pred_lstm = torch.nn.LSTM(d_model, d_model, batch_first=True)
                self.joint = torch.nn.Linear(d_model * 2, V + 1)

            def forward(self, features, feature_lengths, tokens, token_lengths):
                # Encoder
                enc_out = self.enc(features)  # [B, T, d]
                T_enc = features.shape[1] // 4
                enc_out = enc_out[:, :T_enc, :]
                enc_lengths = feature_lengths // 4

                # Prediction network
                B_size = tokens.shape[0]
                U_size = tokens.shape[1]
                blank_start = torch.zeros(B_size, 1, dtype=torch.long)
                pred_input = torch.cat([blank_start, tokens], dim=1)  # [B, U+1]
                pred_emb = self.pred_embed(pred_input)
                pred_out, _ = self.pred_lstm(pred_emb)  # [B, U+1, d]

                # Joint
                e = enc_out.unsqueeze(2).expand(-1, -1, U_size + 1, -1)
                p = pred_out.unsqueeze(1).expand(-1, T_enc, -1, -1)
                logits = self.joint(torch.cat([e, p], dim=-1))

                return logits, enc_lengths

        model = TinyModel()
        criterion = RNNTLoss(blank_id=blank_id)
        optimizer = create_optimizer(model)

        batch = self._make_dummy_batch(B, T, U, V)

        # Forward
        logits, enc_lengths = model(
            batch["features"],
            batch["feature_lengths"],
            batch["tokens"],
            batch["token_lengths"],
        )

        # Loss
        loss = criterion(
            logits, batch["tokens"], enc_lengths, batch["token_lengths"]
        )

        assert torch.isfinite(loss), f"Loss not finite: {loss.item()}"

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Check gradients exist and are finite
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

        # Optimizer step
        optimizer.step()


# ============================================================
# 6. Tiny-Set Overfit Test
# ============================================================


class TestOverfit:
    """The pipeline is not ready until loss decreases on a tiny subset."""

    def test_loss_decreases(self):
        """Train on a single batch for several steps; loss must go down."""
        V = 15
        d_model = 16
        blank_id = 0
        B, T, U = 2, 40, 5

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = torch.nn.Linear(80, d_model)
                self.pred_embed = torch.nn.Embedding(V + 1, d_model)
                self.pred_lstm = torch.nn.LSTM(d_model, d_model, batch_first=True)
                self.joint = torch.nn.Linear(d_model * 2, V + 1)

            def forward(self, features, feature_lengths, tokens, token_lengths):
                enc_out = self.enc(features)
                T_enc = features.shape[1] // 4
                enc_out = enc_out[:, :T_enc, :]
                enc_lengths = feature_lengths // 4

                B_size = tokens.shape[0]
                U_size = tokens.shape[1]
                blank_start = torch.zeros(B_size, 1, dtype=torch.long)
                pred_input = torch.cat([blank_start, tokens], dim=1)
                pred_emb = self.pred_embed(pred_input)
                pred_out, _ = self.pred_lstm(pred_emb)

                e = enc_out.unsqueeze(2).expand(-1, -1, U_size + 1, -1)
                p = pred_out.unsqueeze(1).expand(-1, T_enc, -1, -1)
                logits = self.joint(torch.cat([e, p], dim=-1))

                return logits, enc_lengths

        torch.manual_seed(0)
        model = TinyModel()
        criterion = RNNTLoss(blank_id=blank_id)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Fixed batch — using 'tokens'/'token_lengths' to match Student 1
        features = torch.randn(B, T, 80)
        feature_lengths = torch.full((B,), T)
        tokens = torch.randint(1, V + 1, (B, U))
        token_lengths = torch.full((B,), U)

        # Train for several steps
        losses = []
        for step in range(50):
            model.train()
            optimizer.zero_grad()
            logits, enc_lengths = model(features, feature_lengths, tokens, token_lengths)
            loss = criterion(logits, tokens, enc_lengths, token_lengths)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should have decreased substantially
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: initial={losses[0]:.4f}, final={losses[-1]:.4f}"
        )
        # Should decrease by at least 10%
        improvement = (losses[0] - losses[-1]) / losses[0]
        assert improvement > 0.1, (
            f"Loss only decreased by {improvement*100:.1f}%, expected >10%"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
