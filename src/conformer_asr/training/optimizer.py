"""
Adam optimizer configured per the original Conformer paper.

Paper parameters:
    beta_1 = 0.9
    beta_2 = 0.98
    epsilon = 1e-9

Note: We use standard Adam (not AdamW). The paper uses explicit L2
regularization, which is NOT equivalent to AdamW weight decay.
L2 regularization is applied separately via the loss function.
"""

import torch


def create_optimizer(
    model: torch.nn.Module,
    lr: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.98),
    eps: float = 1e-9,
    weight_decay: float = 1e-6,
) -> torch.optim.Adam:
    """Create Adam optimizer with the paper's hyperparameters.

    The paper specifies L2 regularization of 1e-6. We implement this
    via Adam's weight_decay parameter (which adds L2 penalty to the
    gradient). This is standard L2 regularization, NOT decoupled
    weight decay as in AdamW.

    Args:
        model: The Conformer model.
        lr: Initial learning rate (typically 0, scheduler controls this).
        betas: Adam beta coefficients.
        eps: Adam epsilon for numerical stability.
        weight_decay: L2 regularization coefficient.

    Returns:
        Configured Adam optimizer.
    """
    # Separate parameters that should and shouldn't have weight decay
    # Bias and normalization parameters typically don't get L2 regularization
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Don't apply weight decay to bias terms and layer norm parameters
        if "bias" in name or "norm" in name or "ln" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.Adam(
        param_groups,
        lr=lr,
        betas=betas,
        eps=eps,
    )

    return optimizer
