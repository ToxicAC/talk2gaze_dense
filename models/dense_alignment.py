"""Dense visual-text alignment heads used by Talk2Gaze-Dense."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def heatmap_weighted_pool(feature_map: torch.Tensor, heatmap: torch.Tensor) -> torch.Tensor:
    """Pool a dense feature map with a resized softmax heatmap."""

    if heatmap.ndim != 3:
        raise ValueError("Expected heatmap shape [B,H,W]")
    weights = F.interpolate(
        heatmap.unsqueeze(1),
        size=feature_map.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    weights = F.softmax(weights.flatten(start_dim=1), dim=1).view_as(weights)
    return (feature_map * weights.unsqueeze(1)).sum(dim=(-2, -1))


class DenseAlignmentHead(nn.Module):
    """Project dense gaze features into a space where text queries can localize targets."""

    def __init__(self, feature_dim: int, align_dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = int(hidden_dim or max(feature_dim, align_dim))
        self.pixel_proj = nn.Conv2d(feature_dim, align_dim, kernel_size=1)
        self.visual_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, align_dim),
        )

    def project_pixels(self, feature_map: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.pixel_proj(feature_map), dim=1)

    def similarity_map(self, feature_map: torch.Tensor, q_text: torch.Tensor) -> torch.Tensor:
        """Compute `S_text`, a text-guided response map over spatial positions."""

        projected = self.project_pixels(feature_map)
        q_text = F.normalize(q_text, dim=1)
        return torch.einsum("bc,bchw->bhw", q_text, projected)

    def pool_visual(self, feature_map: torch.Tensor, heatmap: torch.Tensor) -> torch.Tensor:
        pooled = heatmap_weighted_pool(feature_map, heatmap)
        return F.normalize(self.visual_proj(pooled), dim=1)

    @staticmethod
    def resize_map(logits: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(
            logits.unsqueeze(1),
            size=out_hw,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

