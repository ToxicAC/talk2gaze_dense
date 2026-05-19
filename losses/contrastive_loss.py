"""Batch-unique label contrastive loss for pooled visual/text features."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualTextContrastiveLoss(nn.Module):
    """InfoNCE-style contrastive loss using unique labels in the batch."""

    def __init__(self, temperature_init: float = 0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / temperature_init).log())

    def forward(
        self,
        z_visual: torch.Tensor,
        q_text: torch.Tensor,
        label_ids: torch.Tensor,
        logit_scale: torch.Tensor | None = None,
        return_stats: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        if z_visual is None or q_text is None:
            zero = label_ids.new_tensor(0.0, dtype=torch.float32)
            if return_stats:
                return zero, {"positive_similarity": float("nan"), "negative_similarity": float("nan")}
            return zero

        z_visual = F.normalize(z_visual, dim=1)
        q_text = F.normalize(q_text, dim=1)
        unique_labels, inverse = torch.unique(label_ids, sorted=True, return_inverse=True)

        visual_proto = []
        text_proto = []
        for label in unique_labels:
            mask = label_ids == label
            visual_proto.append(z_visual[mask].mean(dim=0))
            text_proto.append(q_text[mask].mean(dim=0))
        visual_proto = F.normalize(torch.stack(visual_proto, dim=0), dim=1)
        text_proto = F.normalize(torch.stack(text_proto, dim=0), dim=1)

        scale_source = self.logit_scale if logit_scale is None else logit_scale
        scale = scale_source.exp().clamp(max=100.0)
        logits_v2t = scale * (z_visual @ text_proto.t())
        logits_t2v = scale * (q_text @ visual_proto.t())
        loss = 0.5 * (
            F.cross_entropy(logits_v2t, inverse) +
            F.cross_entropy(logits_t2v, inverse)
        )

        if not return_stats:
            return loss

        pos = logits_v2t.gather(1, inverse.unsqueeze(1)).mean().item()
        neg_mask = torch.ones_like(logits_v2t, dtype=torch.bool)
        neg_mask.scatter_(1, inverse.unsqueeze(1), False)
        neg = logits_v2t[neg_mask].mean().item() if neg_mask.any() else float("nan")
        return loss, {
            "positive_similarity": float(pos),
            "negative_similarity": float(neg),
        }
