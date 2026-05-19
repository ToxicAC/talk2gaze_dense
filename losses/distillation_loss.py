"""Teacher-to-student dense map distillation losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Distill a teacher text map into a student correction map."""

    def __init__(self, loss_type: str = "kl"):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return F.mse_loss(student_logits, teacher_logits.detach())
        if self.loss_type == "kl":
            student = F.log_softmax(student_logits.flatten(start_dim=1), dim=1)
            teacher = F.softmax(teacher_logits.detach().flatten(start_dim=1), dim=1)
            return F.kl_div(student, teacher, reduction="batchmean")
        raise ValueError(f"Unsupported distillation loss: {self.loss_type}")
