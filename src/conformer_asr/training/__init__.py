"""
Training package for Conformer Small RNN-Transducer.

Exports:
    RNNTLoss           – RNN-T loss wrapper around torchaudio
    create_optimizer   – Adam optimizer with paper hyperparameters
    TransformerScheduler – Warmup + inverse sqrt decay LR schedule
    CheckpointManager  – Save/load training state
    Trainer            – Full training and validation loop
"""

from .loss import RNNTLoss
from .optimizer import create_optimizer
from .scheduler import TransformerScheduler
from .checkpoint import CheckpointManager
from .trainer import Trainer

__all__ = [
    "RNNTLoss",
    "create_optimizer",
    "TransformerScheduler",
    "CheckpointManager",
    "Trainer",
]
