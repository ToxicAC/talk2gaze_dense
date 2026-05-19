"""Losses for Talk2Gaze-Dense."""

from .contrastive_loss import VisualTextContrastiveLoss
from .dense_gaze_loss import DenseGazeLoss
from .distillation_loss import DistillationLoss
from .structure_consistency_loss import StructureConsistencyLoss

__all__ = [
    "DenseGazeLoss",
    "DistillationLoss",
    "StructureConsistencyLoss",
    "VisualTextContrastiveLoss",
]

