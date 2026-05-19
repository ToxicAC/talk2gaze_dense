"""MVP-inspired similarity structure consistency loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StructureConsistencyLoss(nn.Module):
    """Align visual and textual pairwise similarity structure within a batch."""

    def forward(self, z_visual: torch.Tensor, q_text: torch.Tensor) -> torch.Tensor:
        if z_visual is None or q_text is None:
            device = q_text.device if q_text is not None else z_visual.device
            return torch.tensor(0.0, device=device)
        z_visual = F.normalize(z_visual, dim=1)
        q_text = F.normalize(q_text, dim=1)
        visual_sim = z_visual @ z_visual.t()
        text_sim = q_text @ q_text.t()
        return F.mse_loss(visual_sim, text_sim)

