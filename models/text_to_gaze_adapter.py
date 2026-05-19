"""Mapping from CLIP/source text embeddings into gaze-alignment space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextToGazeAdapter(nn.Module):
    """Learned mapping `psi` from text embedding space to dense gaze feature space."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        adapter_type: str = "nonlinear",
        hidden_dim: int | None = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.adapter_type = adapter_type
        hidden_dim = int(hidden_dim or output_dim)

        if adapter_type == "identity":
            if self.input_dim != self.output_dim:
                raise ValueError("identity adapter requires input_dim == output_dim")
            self.net = nn.Identity()
        elif adapter_type == "linear":
            self.net = nn.Sequential(
                nn.LayerNorm(self.input_dim),
                nn.Linear(self.input_dim, self.output_dim),
            )
        elif adapter_type == "nonlinear":
            self.net = nn.Sequential(
                nn.LayerNorm(self.input_dim),
                nn.Linear(self.input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.output_dim),
            )
        else:
            raise ValueError(f"Unsupported adapter_type: {adapter_type}")

    def forward(self, text_embedding: torch.Tensor) -> torch.Tensor:
        projected = self.net(text_embedding.float())
        return F.normalize(projected, dim=1)

