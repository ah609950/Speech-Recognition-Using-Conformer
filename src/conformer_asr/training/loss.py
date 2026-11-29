"""
RNN-Transducer negative log-likelihood loss.

Uses torchaudio.functional.rnnt_loss which implements the forward-backward
algorithm to efficiently sum over all valid alignments.

Loss: L_RNNT(theta) = -log P_theta(y | x)

The transducer computes P(y|x) by summing over all valid alignment paths
through the time/token grid. Each path's probability is the product of
step probabilities from the joint network.
"""

import torch
import torchaudio


class RNNTLoss(torch.nn.Module):
    """Wrapper around torchaudio's RNN-T loss.

    Args:
        blank_id: Index of the blank symbol in the vocabulary.
            Must be consistent with the tokenizer.
        reduction: 'mean', 'sum', or 'none'.
        fused_log_softmax: If True, the loss function applies log_softmax
            internally. Logits should be unnormalized.
    """

    def __init__(
        self,
        blank_id: int,
        reduction: str = "mean",
        fused_log_softmax: bool = True,
    ):
        super().__init__()
        self.blank_id = blank_id
        self.reduction = reduction
        self.fused_log_softmax = fused_log_softmax

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        logit_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute RNN-T loss.

        Args:
            logits: [B, T_enc, U+1, vocab_size] - unnormalized joint network output.
            targets: [B, U] - target token IDs (without blank).
            logit_lengths: [B] - number of valid encoder time steps per sample.
            target_lengths: [B] - number of valid target tokens per sample.

        Returns:
            Scalar loss (if reduction='mean' or 'sum') or [B] losses.
        """
        # torchaudio.functional.rnnt_loss expects:
        #   logits: (B, T, U+1, V+1) float
        #   targets: (B, U) int32
        #   logit_lengths: (B,) int32
        #   target_lengths: (B,) int32
        loss = torchaudio.functional.rnnt_loss(
            logits=logits.float(),
            targets=targets.to(torch.int32),
            logit_lengths=logit_lengths.to(torch.int32),
            target_lengths=target_lengths.to(torch.int32),
            blank=self.blank_id,
            reduction=self.reduction,
            fused_log_softmax=self.fused_log_softmax,
        )
        return loss
