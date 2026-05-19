"""SemGaze JSON dataset wrapper for Talk2Gaze-Dense."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Sequence

from PIL import Image
import torch

from gaze_text_align.datasets.gazefollow_text import build_gazelle_transform
from gaze_text_align.utils.common import load_json
from gaze_text_align.utils.env import ensure_repo_paths

from .prompt_builder import PromptBuilder, direction_bin

ensure_repo_paths()
from gazelle.utils import get_heatmap, horiz_flip, random_bbox_jitter, random_crop  # noqa: E402


def _mean_gaze_point(gaze_points_norm: torch.Tensor) -> torch.Tensor:
    if gaze_points_norm.numel() == 0:
        return torch.tensor([0.5, 0.5], dtype=torch.float32)
    return gaze_points_norm.float().mean(dim=0)


class Talk2GazeSemGazeDataset(torch.utils.data.Dataset):
    """Head-level SemGaze dataset reused by the Talk2Gaze-Dense branch."""

    def __init__(
        self,
        image_root: str,
        json_path: str,
        prompt_mode: str = "mixed",
        augment: bool = False,
        heatmap_size: int = 64,
        enable_relation_tokens: bool = False,
    ):
        self.image_root = Path(image_root)
        self.samples = load_json(json_path)
        self.transform = build_gazelle_transform()
        self.augment = augment
        self.heatmap_size = int(heatmap_size)
        self.prompt_builder = PromptBuilder(
            prompt_mode=prompt_mode,
            enable_relation_tokens=enable_relation_tokens,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = copy.deepcopy(self.samples[index])
        image = Image.open(self.image_root / sample["path"]).convert("RGB")

        bbox = list(sample["bbox"])
        gaze_points = [list(point) for point in sample.get("gaze", [])]
        gazex = [float(point[0]) for point in gaze_points]
        gazey = [float(point[1]) for point in gaze_points]
        inout = int(sample.get("inout", 1))

        if self.augment:
            if torch.rand(()) <= 0.5:
                image, bbox, gazex, gazey = random_crop(image, bbox, gazex, gazey, inout == 1)
            if torch.rand(()) <= 0.5:
                image, bbox, gazex, gazey = horiz_flip(image, bbox, gazex, gazey, inout == 1)
            if torch.rand(()) <= 0.5:
                bbox = random_bbox_jitter(image, bbox)

        width, height = image.size
        image_tensor = self.transform(image)

        bbox_norm = torch.tensor(
            [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height],
            dtype=torch.float32,
        )
        gaze_points_norm = torch.tensor(
            [[x / width, y / height] for x, y in zip(gazex, gazey)],
            dtype=torch.float32,
        )
        if gaze_points_norm.numel() == 0:
            gaze_points_norm = torch.zeros((0, 2), dtype=torch.float32)

        heatmap_point = _mean_gaze_point(gaze_points_norm)
        gaze_heatmap = get_heatmap(
            float(heatmap_point[0].item()),
            float(heatmap_point[1].item()),
            self.heatmap_size,
            self.heatmap_size,
        )

        head_center_x = float((bbox[0] + bbox[2]) * 0.5 / width)
        head_center_y = float((bbox[1] + bbox[3]) * 0.5 / height)
        relation_direction_id = direction_bin(
            head_center_x,
            head_center_y,
            float(heatmap_point[0].item()),
            float(heatmap_point[1].item()),
        )

        semantic_label = str(sample.get("semantic_label", "other"))
        prompt_texts = self.prompt_builder.build(semantic_label)

        return {
            "image": image_tensor,
            "image_path": sample["path"],
            "head_bbox": torch.tensor(bbox, dtype=torch.float32),
            "head_bbox_norm": bbox_norm,
            "gaze_heatmap": gaze_heatmap.float(),
            "gaze_points_norm": gaze_points_norm,
            "semantic_label": semantic_label,
            "semantic_label_id": int(sample.get("semantic_label_id", 0)),
            "semantic_multi_label_ids_eval": list(sample.get("semantic_multi_label_ids_eval", [])),
            "prompt_texts": prompt_texts,
            "is_other": bool(sample.get("is_other", False)),
            "relation_direction_id": relation_direction_id,
            "width": int(width),
            "height": int(height),
            "head_id": int(sample.get("head_id", index)),
            "inout": inout,
            "inout_valid": int(inout != -1),
        }


def collate_talk2gaze(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Collate head-level samples into the grouping expected by Gazelle."""

    gaze_points_norm = [item["gaze_points_norm"] for item in batch]
    gaze_norm_grouped = [
        [[point.tolist() for point in item["gaze_points_norm"]]]
        for item in batch
    ]
    return {
        "images": torch.stack([item["image"] for item in batch]),
        "image_paths": [item["image_path"] for item in batch],
        "head_bboxes": [[item["head_bbox_norm"].tolist()] for item in batch],
        "head_bbox_norm": torch.stack([item["head_bbox_norm"] for item in batch]),
        "head_bbox": torch.stack([item["head_bbox"] for item in batch]),
        "gaze_heatmaps": torch.stack([item["gaze_heatmap"] for item in batch]),
        "gaze_points_norm": gaze_points_norm,
        "gazes_norm_grouped": gaze_norm_grouped,
        "semantic_labels": [item["semantic_label"] for item in batch],
        "semantic_label_ids": torch.tensor([item["semantic_label_id"] for item in batch], dtype=torch.long),
        "semantic_multi_label_ids_eval": [item["semantic_multi_label_ids_eval"] for item in batch],
        "prompt_texts": [item["prompt_texts"] for item in batch],
        "is_other": torch.tensor([item["is_other"] for item in batch], dtype=torch.bool),
        "relation_direction_ids": torch.tensor([item["relation_direction_id"] for item in batch], dtype=torch.long),
        "widths": [item["width"] for item in batch],
        "heights": [item["height"] for item in batch],
        "head_ids": [item["head_id"] for item in batch],
        "inout": torch.tensor([item["inout"] for item in batch], dtype=torch.float32),
        "inout_valid": torch.tensor([item["inout_valid"] for item in batch], dtype=torch.float32),
        "batch_size": len(batch),
    }

