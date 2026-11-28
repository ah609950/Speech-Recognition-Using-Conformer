"""
Transformer-style learning rate schedule with warmup.

From the original Conformer paper (following Vaswani et al.):

    lr = peak_lr * min(step^{-0.5}, step * warmup_steps^{-1.5})

Where:
    peak_lr = 0.05 / sqrt(d_model)
    warmup_steps = 10,000 (from the paper)
    d_model = 144 (encoder dimension for Conformer Small)

During warmup (step <= warmup_steps):
    lr increases linearly from 0 to peak_lr

After warmup:
    lr decays proportionally to step^{-0.5}
"""

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


class TransformerScheduler(LambdaLR):
    """Transformer learning rate schedule with linear warmup and inverse sqrt decay.

    Args:
        optimizer: The optimizer to schedule.
        d_model: Model dimension (144 for Conformer Small).
        warmup_steps: Number of warmup steps (10,000 from the paper).
        last_epoch: The index of the last epoch (for resuming).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        d_model: int = 144,
        warmup_steps: int = 10_000,
        last_epoch: int = -1,
    ):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.peak_lr = 0.05 / math.sqrt(d_model)

        # We set each param group's LR to peak_lr so LambdaLR's
        # multiplier operates relative to the peak.
        for group in optimizer.param_groups:
            group["lr"] = self.peak_lr
            group["initial_lr"] = self.peak_lr

        def lr_lambda(step: int) -> float:
            # Step 0 would cause division by zero; return 0
            if step == 0:
                return 0.0
            # LambdaLR multiplies initial_lr * lambda(step), so lambda
            # returns a fraction of peak_lr.
            #   During warmup:  step / warmup_steps  (linear ramp to 1.0)
            #   After warmup:   sqrt(warmup_steps / step)  (inverse sqrt decay)
            return min(
                step * (warmup_steps ** (-1.0)),
                math.sqrt(warmup_steps) * step ** (-0.5),
            )

        super().__init__(optimizer, lr_lambda, last_epoch=last_epoch)

    def get_current_lr(self) -> float:
        """Return the current learning rate (convenience method)."""
        return self.get_last_lr()[0]
