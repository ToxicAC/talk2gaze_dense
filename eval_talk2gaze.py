"""Evaluation entrypoint and helpers for Talk2Gaze-Dense."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import ensure_dir, load_yaml, save_json, save_yaml
from gaze_text_align.utils.eval import compute_text_alignment_stats, evaluate_grouped_heatmaps

from talk2gaze_dense.data.semgaze_dataset import Talk2GazeSemGazeDataset, collate_talk2gaze
from talk2gaze_dense.losses import (
    DenseGazeLoss,
    DistillationLoss,
    StructureConsistencyLoss,
    VisualTextContrastiveLoss,
)
from talk2gaze_dense.models.talk2gaze_model import Talk2GazeDenseModel


DEFAULTS = {
    "config": None,
    "mode": "baseline",
    "data_root": "/mnt/hdd/Dataset/gaze/gazefollow_extended",
    "train_json": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_semgaze_preprocessed.json",
    "val_json": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/val_semgaze_preprocessed.json",
    "test_json": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json",
    "vocab": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/vocabulary_semgaze.json",
    "clip_text_embeddings": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/clip_semantic_text_embeddings.pt",
    "prompt_cache": None,
    "gazelle_ckpt": None,
    "backbone": "gazelle_dinov2_vitb14",
    "freeze_backbone": True,
    "head_prompt_mode": "early",
    "clip_model": "ViT-B/16",
    "prompt_mode": "mixed",
    "text_source": "clip",
    "adapter_type": "nonlinear",
    "align_dim": None,
    "enable_text_branch": True,
    "enable_student_head": False,
    "enable_relation_tokens": False,
    "semantic_other_threshold": None,
    "gate_init": 0.0,
    "augment_train": True,
    "pooling_source": "gt",
    "eval_pooling_source": "pred",
    "dense_loss_type": "bce",
    "distill_loss_type": "kl",
    "lambda_gaze": 1.0,
    "lambda_main": 0.5,
    "lambda_dense": 0.1,
    "lambda_contrast": 0.05,
    "lambda_struct": 0.0,
    "lambda_distill": 0.1,
    "epochs": 15,
    "batch_size": 60,
    "lr": 1e-3,
    "num_workers": 8,
    "log_interval": 20,
    "eval_interval": 1,
    "eval_max_batches": -1,
    "best_metric": "MinL2_final",
    "best_mode": "min",
    "output_dir": None,
}


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_json", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=60)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--eval_max_batches", type=int, default=-1)
    parser.add_argument("--force_oracle", type=str2bool, default=False)
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> Dict[str, object]:
    cli_config = vars(args).copy()
    config = DEFAULTS.copy()
    if args.config:
        yaml_config = load_yaml(args.config) or {}
        if not isinstance(yaml_config, dict):
            raise TypeError(f"Config file {args.config} must parse to a dict")
        config.update(yaml_config)
    for key, value in cli_config.items():
        if key == "config":
            config[key] = value
            continue
        default_value = DEFAULTS.get(key)
        if value not in {None, ""} and value != default_value:
            config[key] = value
    return config


def build_model(config: Dict[str, object], device: torch.device) -> Talk2GazeDenseModel:
    model = Talk2GazeDenseModel(
        model_name=str(config["backbone"]),
        freeze_backbone=bool(config.get("freeze_backbone", True)),
        head_prompt_mode=str(config.get("head_prompt_mode", "early")),
        gazelle_ckpt=str(config.get("gazelle_ckpt")) if config.get("gazelle_ckpt") else None,
        vocab=str(config["vocab"]),
        clip_text_embeddings=str(config["clip_text_embeddings"]),
        prompt_cache=str(config.get("prompt_cache")) if config.get("prompt_cache") else None,
        clip_model=str(config.get("clip_model", "ViT-B/16")),
        text_source=str(config.get("text_source", "clip")),
        adapter_type=str(config.get("adapter_type", "nonlinear")),
        align_dim=config.get("align_dim"),
        enable_text_branch=bool(config.get("enable_text_branch", True)),
        enable_student_head=bool(config.get("enable_student_head", False)),
        enable_relation_tokens=bool(config.get("enable_relation_tokens", False)),
        semantic_other_threshold=config.get("semantic_other_threshold"),
        gate_init=float(config.get("gate_init", 0.0)),
    )
    return model.to(device)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str) -> Dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    return checkpoint if isinstance(checkpoint, dict) else {}


def grouped_from_tensor(tensor: Optional[torch.Tensor], apply_sigmoid: bool = False):
    if tensor is None:
        return None
    if apply_sigmoid:
        tensor = torch.sigmoid(tensor)
    return [[tensor[idx].detach().cpu()] for idx in range(tensor.shape[0])]


def mean_or_nan(values: List[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def build_eval_loader(config: Dict[str, object], split_json: str) -> DataLoader:
    dataset = Talk2GazeSemGazeDataset(
        image_root=str(config["data_root"]),
        json_path=split_json,
        prompt_mode=str(config.get("prompt_mode", "mixed")),
        augment=False,
        enable_relation_tokens=bool(config.get("enable_relation_tokens", False)),
    )
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 60)),
        shuffle=False,
        num_workers=int(config.get("num_workers", 4)),
        collate_fn=collate_talk2gaze,
    )


def mode_correction_source(mode: str, force_oracle: bool = False) -> str:
    if force_oracle:
        return "text"
    if mode == "text_oracle_correction":
        return "text"
    if mode == "student_distill":
        return "student"
    return "none"


def mode_uses_text(mode: str, config: Dict[str, object]) -> bool:
    return bool(config.get("enable_text_branch", True)) and mode != "baseline"


@torch.no_grad()
def evaluate_model(
    model: Talk2GazeDenseModel,
    data_loader: DataLoader,
    device: torch.device,
    config: Dict[str, object],
    max_batches: int = -1,
    force_oracle: bool = False,
) -> Dict[str, float]:
    dense_loss_fn = DenseGazeLoss(str(config.get("dense_loss_type", "bce")))
    contrastive_loss_fn = VisualTextContrastiveLoss().to(device)
    structure_loss_fn = StructureConsistencyLoss()
    distill_loss_fn = DistillationLoss(str(config.get("distill_loss_type", "kl")))

    mode = str(config.get("mode", "baseline"))
    correction_source = mode_correction_source(mode, force_oracle=force_oracle)
    use_text = mode_uses_text(mode, config)
    pooling_source = str(config.get("eval_pooling_source", "pred"))

    main_grouped = []
    final_grouped = []
    text_grouped = []
    student_grouped = []
    gaze_groups = []
    heights = []
    widths = []

    loss_dense_values: List[float] = []
    loss_contrast_values: List[float] = []
    loss_struct_values: List[float] = []
    loss_distill_values: List[float] = []
    pos_sim_values: List[float] = []
    neg_sim_values: List[float] = []

    for batch_idx, batch in enumerate(data_loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = batch["images"].to(device)
        head_bboxes = batch["head_bboxes"]
        gaze_heatmaps = batch["gaze_heatmaps"].to(device)
        semantic_label_ids = batch["semantic_label_ids"].to(device) if use_text else None
        prompt_texts = batch["prompt_texts"] if use_text else None
        relation_direction_ids = batch["relation_direction_ids"].to(device) if bool(config.get("enable_relation_tokens", False)) else None

        outputs = model(
            images=images,
            head_bboxes=head_bboxes,
            semantic_label_ids=semantic_label_ids,
            prompt_texts=prompt_texts,
            gaze_heatmap_gt=gaze_heatmaps,
            relation_direction_ids=relation_direction_ids,
            pooling_source=pooling_source,
            correction_source=correction_source,
        )

        main_grouped.extend(outputs["heatmap_main"])
        final_grouped.extend(outputs["heatmap_final"])
        gaze_groups.extend(batch["gazes_norm_grouped"])
        heights.extend(batch["heights"])
        widths.extend(batch["widths"])

        if outputs.get("s_text_tensor") is not None:
            text_grouped.extend(grouped_from_tensor(outputs["s_text_tensor"], apply_sigmoid=True))
            loss_dense_values.append(float(dense_loss_fn(outputs["s_text_tensor"], gaze_heatmaps).item()))
        if outputs.get("student_map_tensor") is not None:
            student_grouped.extend(grouped_from_tensor(outputs["student_map_tensor"], apply_sigmoid=True))
            if outputs.get("s_text_tensor") is not None:
                loss_distill_values.append(
                    float(distill_loss_fn(outputs["student_map_tensor"], outputs["s_text_tensor"]).item())
                )
        if outputs.get("visual_pooled") is not None and outputs.get("q_text") is not None:
            contrastive_loss, contrastive_stats = contrastive_loss_fn(
                outputs["visual_pooled"],
                outputs["q_text"],
                semantic_label_ids,
                logit_scale=model.logit_scale,
                return_stats=True,
            )
            loss_contrast_values.append(float(contrastive_loss.item()))
            pos_sim_values.append(float(contrastive_stats["positive_similarity"]))
            neg_sim_values.append(float(contrastive_stats["negative_similarity"]))
            loss_struct_values.append(float(structure_loss_fn(outputs["visual_pooled"], outputs["q_text"]).item()))

    metrics_main = evaluate_grouped_heatmaps(main_grouped, gaze_groups, heights, widths)
    metrics_final = evaluate_grouped_heatmaps(final_grouped, gaze_groups, heights, widths)
    metrics = {
        "AUC_main": metrics_main["AUC"],
        "AvgL2_main": metrics_main["Avg L2"],
        "MinL2_main": metrics_main["Min L2"],
        "AUC_final": metrics_final["AUC"],
        "AvgL2_final": metrics_final["Avg L2"],
        "MinL2_final": metrics_final["Min L2"],
        "delta_final_vs_main_MinL2": metrics_final["Min L2"] - metrics_main["Min L2"],
        "gate_alpha": float(model.gate_alpha.detach().cpu().item()),
        "is_oracle_text_correction": bool(correction_source == "text"),
        "dense_loss": mean_or_nan(loss_dense_values),
        "contrastive_loss": mean_or_nan(loss_contrast_values),
        "structure_loss": mean_or_nan(loss_struct_values),
        "distill_loss": mean_or_nan(loss_distill_values),
        "positive_similarity": mean_or_nan(pos_sim_values),
        "negative_similarity": mean_or_nan(neg_sim_values),
    }

    if text_grouped:
        text_metrics = evaluate_grouped_heatmaps(text_grouped, gaze_groups, heights, widths)
        metrics.update(
            {
                "S_text_AUC": text_metrics["AUC"],
                "S_text_AvgL2": text_metrics["Avg L2"],
                "S_text_MinL2": text_metrics["Min L2"],
            }
        )
        metrics.update(compute_text_alignment_stats(text_grouped, gaze_groups))
    else:
        metrics.update(
            {
                "S_text_AUC": float("nan"),
                "S_text_AvgL2": float("nan"),
                "S_text_MinL2": float("nan"),
                "text_pos_mean": float("nan"),
                "text_neg_mean": float("nan"),
                "text_margin": float("nan"),
            }
        )

    if student_grouped:
        student_metrics = evaluate_grouped_heatmaps(student_grouped, gaze_groups, heights, widths)
        metrics.update(
            {
                "S_student_AUC": student_metrics["AUC"],
                "S_student_AvgL2": student_metrics["Avg L2"],
                "S_student_MinL2": student_metrics["Min L2"],
            }
        )
    else:
        metrics.update(
            {
                "S_student_AUC": float("nan"),
                "S_student_AvgL2": float("nan"),
                "S_student_MinL2": float("nan"),
            }
        )

    return metrics


def main() -> None:
    args = parse_args()
    config = merge_config(args)
    checkpoint_path = str(args.checkpoint)
    output_dir = ensure_dir(args.output_dir or Path(checkpoint_path).resolve().parents[1] / "eval")
    save_yaml(config, output_dir / "eval_config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, checkpoint_path)
    model.eval()

    data_loader = build_eval_loader(config, str(config.get("test_json") or config["val_json"]))
    metrics = evaluate_model(
        model=model,
        data_loader=data_loader,
        device=device,
        config=config,
        max_batches=int(config.get("eval_max_batches", -1)),
        force_oracle=bool(config.get("force_oracle", False)),
    )
    save_json(metrics, output_dir / "metrics.json")
    print(
        "eval "
        f"AUC_final={metrics['AUC_final']:.4f} "
        f"AvgL2_final={metrics['AvgL2_final']:.4f} "
        f"MinL2_final={metrics['MinL2_final']:.4f} "
        f"oracle={metrics['is_oracle_text_correction']}"
    )


if __name__ == "__main__":
    main()
