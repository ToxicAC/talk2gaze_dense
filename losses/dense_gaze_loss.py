"""Dense gaze supervision losses for text and student maps."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseGazeLoss(nn.Module):
    """Heatmap supervision for logits like `S_text` or `S_student`."""

    def __init__(self, loss_type: str = "bce"):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, logits: torch.Tensor, target_heatmap: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "bce":
            return F.binary_cross_entropy_with_logits(logits, target_heatmap)
        if self.loss_type == "mse":
            return F.mse_loss(torch.sigmoid(logits), target_heatmap)
        if self.loss_type == "dice":
            pred = torch.sigmoid(logits).flatten(start_dim=1)
            target = target_heatmap.flatten(start_dim=1)
            intersection = (pred * target).sum(dim=1)
            denom = pred.sum(dim=1) + target.sum(dim=1)
            dice = 1.0 - (2.0 * intersection + 1e-6) / (denom + 1e-6)
            return dice.mean()
        raise ValueError(f"Unsupported dense gaze loss: {self.loss_type}")

