#!/usr/bin/env python3
"""Quick CUDA sanity check for the Conformer training pipeline."""

import sys

print("=" * 50)
print("CUDA Environment Check")
print("=" * 50)

# 1. PyTorch
try:
    import torch
    print(f"\n[OK] PyTorch {torch.__version__}")
except ImportError:
    print("\n[FAIL] PyTorch not installed")
    sys.exit(1)

# 2. CUDA available?
if torch.cuda.is_available():
    print(f"[OK] CUDA is available")
    print(f"     Device: {torch.cuda.get_device_name(0)}")
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"     VRAM:   {total:.1f} GB")
    print(f"     CUDA:   {torch.version.cuda}")
    print(f"     Arch:   {torch.cuda.get_device_capability(0)}")
else:
    print("[FAIL] CUDA not available — training will fall back to CPU")
    sys.exit(1)

# 3. torchaudio + RNN-T loss
try:
    import torchaudio
    print(f"\n[OK] torchaudio {torchaudio.__version__}")

    # Test RNN-T loss on GPU
    B, T, U, V = 1, 10, 5, 20
    logits = torch.randn(B, T, U + 1, V, device="cuda")
    targets = torch.randint(1, V, (B, U), device="cpu", dtype=torch.int32)
    logit_lens = torch.tensor([T], dtype=torch.int32)
    target_lens = torch.tensor([U], dtype=torch.int32)

    loss = torchaudio.functional.rnnt_loss(
        logits.cpu().float(), targets, logit_lens, target_lens,
        blank=0, reduction="mean",
    )
    print(f"[OK] RNN-T loss computes fine (test loss={loss.item():.2f})")
except Exception as e:
    print(f"[FAIL] torchaudio / RNN-T loss error: {e}")

# 4. Quick GPU tensor round-trip
try:
    x = torch.randn(256, 256, device="cuda")
    y = torch.matmul(x, x.T)
    assert torch.isfinite(y).all()
    print("[OK] GPU matmul works")
except Exception as e:
    print(f"[FAIL] GPU compute error: {e}")

# 5. Memory estimate for training
print(f"\n{'=' * 50}")
print("VRAM Budget Estimate (Conformer Small, batch_size=1)")
print("=" * 50)
param_mb = 9.7 * 4  # ~9.7M params × 4 bytes
optim_mb = param_mb * 2  # Adam keeps 2 extra buffers per param
grad_mb = param_mb
# Joint tensor: [1, T'=250, U+1=51, V=1024] × 4 bytes ≈ 50 MB
joint_mb = 250 * 51 * 1024 * 4 / 1024**2
total_est = param_mb + optim_mb + grad_mb + joint_mb

print(f"  Model params:   ~{param_mb:.0f} MB")
print(f"  Optimizer state: ~{optim_mb:.0f} MB")
print(f"  Gradients:       ~{grad_mb:.0f} MB")
print(f"  Joint tensor:    ~{joint_mb:.0f} MB")
print(f"  Estimated total: ~{total_est:.0f} MB")
print(f"  Your VRAM:       ~{total * 1024:.0f} MB")

if total_est < total * 1024 * 0.85:
    print("\n  → Should fit with batch_size=1. You're good to go!")
else:
    print("\n  → Tight fit. Use batch_size=1 + use_amp: true in training.yaml.")

print()