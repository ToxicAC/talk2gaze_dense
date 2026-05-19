"""Train Talk2Gaze-Dense experiments."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import append_csv_row, ensure_dir, load_yaml, save_json, save_yaml

from talk2gaze_dense.data.semgaze_dataset import Talk2GazeSemGazeDataset, collate_talk2gaze
from talk2gaze_dense.eval_talk2gaze import (
    DEFAULTS,
    build_model,
    evaluate_model,
    merge_config as merge_eval_style_config,
)
from talk2gaze_dense.losses import (
    DenseGazeLoss,
    DistillationLoss,
    StructureConsistencyLoss,
    VisualTextContrastiveLoss,
)


STEP_FIELDS = [
    "epoch",
    "step",
    "global_step",
    "lr",
    "loss_total",
    "loss_gaze",
    "loss_main",
    "loss_dense",
    "loss_contrast",
    "loss_struct",
    "loss_distill",
    "gate_alpha",
    "gpu_mem_mb",
]

EPOCH_FIELDS = [
    "epoch",
    "train_loss_total",
    "train_loss_gaze",
    "train_loss_main",
    "train_loss_dense",
    "train_loss_contrast",
    "train_loss_struct",
    "train_loss_distill",
    "AUC_main",
    "AvgL2_main",
    "MinL2_main",
    "AUC_final",
    "AvgL2_final",
    "MinL2_final",
    "delta_final_vs_main_MinL2",
    "S_text_AUC",
    "S_text_AvgL2",
    "S_text_MinL2",
    "text_pos_mean",
    "text_neg_mean",
    "text_margin",
    "S_student_AUC",
    "S_student_AvgL2",
    "S_student_MinL2",
    "dense_loss",
    "contrastive_loss",
    "structure_loss",
    "distill_loss",
    "positive_similarity",
    "negative_similarity",
    "gate_alpha",
    "is_oracle_text_correction",
    "best_epoch",
    "best_metric_value",
    "epoch_time_sec",
]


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
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--mode", type=str, default="baseline")
    parser.add_argument("--batch_size", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--eval_max_batches", type=int, default=-1)
    parser.add_argument("--quiet", type=str2bool, default=False)
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> Dict[str, object]:
    return merge_eval_style_config(args)


def build_train_loader(config: Dict[str, object]) -> DataLoader:
    dataset = Talk2GazeSemGazeDataset(
        image_root=str(config["data_root"]),
        json_path=str(config["train_json"]),
        prompt_mode=str(config.get("prompt_mode", "mixed")),
        augment=bool(config.get("augment_train", True)),
        enable_relation_tokens=bool(config.get("enable_relation_tokens", False)),
    )
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 60)),
        shuffle=True,
        num_workers=int(config.get("num_workers", 8)),
        collate_fn=collate_talk2gaze,
        drop_last=False,
    )


def current_gpu_mem_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_allocated() / (1024.0 * 1024.0))


def compute_grad_norm(parameters) -> float:
    total_norm_sq = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        grad_norm = parameter.grad.detach().data.norm(2).item()
        total_norm_sq += grad_norm * grad_norm
    return math.sqrt(total_norm_sq)


def mode_settings(config: Dict[str, object]) -> Dict[str, object]:
    mode = str(config.get("mode", "baseline"))
    if mode == "baseline":
        return {"use_text": False, "correction_source": "none"}
    if mode == "text_dense_aux":
        return {"use_text": True, "correction_source": "none"}
    if mode == "text_oracle_correction":
        return {"use_text": True, "correction_source": "text"}
    if mode == "student_distill":
        return {"use_text": True, "correction_source": "student"}
    raise ValueError(f"Unsupported mode: {mode}")


def mean_metric(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def main() -> None:
    args = parse_args()
    config = merge_config(args)

    config_name = Path(str(config["config"])).stem if config.get("config") else str(config.get("mode", "run"))
    output_dir = ensure_dir(config.get("output_dir") or Path("experiments_talk2gaze") / config_name)
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    save_yaml(config, output_dir / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)

    train_loader = build_train_loader(config)
    val_loader = DataLoader(
        Talk2GazeSemGazeDataset(
            image_root=str(config["data_root"]),
            json_path=str(config["val_json"]),
            prompt_mode=str(config.get("prompt_mode", "mixed")),
            augment=False,
            enable_relation_tokens=bool(config.get("enable_relation_tokens", False)),
        ),
        batch_size=int(config.get("batch_size", 60)),
        shuffle=False,
        num_workers=int(config.get("num_workers", 8)),
        collate_fn=collate_talk2gaze,
    )

    optimizer = torch.optim.Adam([parameter for parameter in model.parameters() if parameter.requires_grad], lr=float(config["lr"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config.get("epochs", 15)),
        eta_min=1e-7,
    )

    dense_loss_fn = DenseGazeLoss(str(config.get("dense_loss_type", "bce")))
    contrastive_loss_fn = VisualTextContrastiveLoss().to(device)
    structure_loss_fn = StructureConsistencyLoss()
    distill_loss_fn = DistillationLoss(str(config.get("distill_loss_type", "kl")))

    settings = mode_settings(config)
    best_value = None
    best_epoch = -1
    global_step = 0

    for epoch in range(1, int(config.get("epochs", 15)) + 1):
        model.train()
        epoch_start = time.time()

        running_total: List[float] = []
        running_gaze: List[float] = []
        running_main: List[float] = []
        running_dense: List[float] = []
        running_contrast: List[float] = []
        running_struct: List[float] = []
        running_distill: List[float] = []

        progress = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            disable=bool(config.get("quiet", False)),
            leave=False,
        )
        for step, batch in progress:
            images = batch["images"].to(device)
            head_bboxes = batch["head_bboxes"]
            gaze_heatmaps = batch["gaze_heatmaps"].to(device)
            semantic_label_ids = batch["semantic_label_ids"].to(device) if settings["use_text"] else None
            prompt_texts = batch["prompt_texts"] if settings["use_text"] else None
            relation_direction_ids = batch["relation_direction_ids"].to(device) if bool(config.get("enable_relation_tokens", False)) else None

            outputs = model(
                images=images,
                head_bboxes=head_bboxes,
                semantic_label_ids=semantic_label_ids,
                prompt_texts=prompt_texts,
                gaze_heatmap_gt=gaze_heatmaps,
                relation_direction_ids=relation_direction_ids,
                pooling_source=str(config.get("pooling_source", "gt")),
                correction_source=str(settings["correction_source"]),
            )

            loss_gaze = F.binary_cross_entropy(outputs["heatmap_final_tensor"], gaze_heatmaps)
            loss_main = torch.tensor(0.0, device=device)
            loss_dense = torch.tensor(0.0, device=device)
            loss_contrast = torch.tensor(0.0, device=device)
            loss_struct = torch.tensor(0.0, device=device)
            loss_distill = torch.tensor(0.0, device=device)

            if settings["correction_source"] != "none" or float(config.get("lambda_main", 0.0)) > 0:
                loss_main = F.binary_cross_entropy(outputs["heatmap_main_tensor"], gaze_heatmaps)
            if outputs.get("s_text_tensor") is not None and float(config.get("lambda_dense", 0.0)) > 0:
                loss_dense = dense_loss_fn(outputs["s_text_tensor"], gaze_heatmaps)
            if outputs.get("visual_pooled") is not None and outputs.get("q_text") is not None and float(config.get("lambda_contrast", 0.0)) > 0:
                loss_contrast = contrastive_loss_fn(
                    outputs["visual_pooled"],
                    outputs["q_text"],
                    semantic_label_ids,
                    logit_scale=model.logit_scale,
                )
            if outputs.get("visual_pooled") is not None and outputs.get("q_text") is not None and float(config.get("lambda_struct", 0.0)) > 0:
                loss_struct = structure_loss_fn(outputs["visual_pooled"], outputs["q_text"])
            if outputs.get("student_map_tensor") is not None and outputs.get("s_text_tensor") is not None and float(config.get("lambda_distill", 0.0)) > 0:
                loss_distill = distill_loss_fn(outputs["student_map_tensor"], outputs["s_text_tensor"].detach())

            loss_total = (
                float(config.get("lambda_gaze", 1.0)) * loss_gaze
                + float(config.get("lambda_main", 0.0)) * loss_main
                + float(config.get("lambda_dense", 0.0)) * loss_dense
                + float(config.get("lambda_contrast", 0.0)) * loss_contrast
                + float(config.get("lambda_struct", 0.0)) * loss_struct
                + float(config.get("lambda_distill", 0.0)) * loss_distill
            )

            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            optimizer.step()

            global_step += 1
            running_total.append(float(loss_total.item()))
            running_gaze.append(float(loss_gaze.item()))
            running_main.append(float(loss_main.item()))
            running_dense.append(float(loss_dense.item()))
            running_contrast.append(float(loss_contrast.item()))
            running_struct.append(float(loss_struct.item()))
            running_distill.append(float(loss_distill.item()))

            grad_norm = compute_grad_norm(model.parameters())
            lr = float(optimizer.param_groups[0]["lr"])
            step_row = {
                "epoch": epoch,
                "step": step,
                "global_step": global_step,
                "lr": lr,
                "loss_total": float(loss_total.item()),
                "loss_gaze": float(loss_gaze.item()),
                "loss_main": float(loss_main.item()),
                "loss_dense": float(loss_dense.item()),
                "loss_contrast": float(loss_contrast.item()),
                "loss_struct": float(loss_struct.item()),
                "loss_distill": float(loss_distill.item()),
                "gate_alpha": float(model.gate_alpha.detach().cpu().item()),
                "gpu_mem_mb": current_gpu_mem_mb(),
            }
            append_csv_row(output_dir / "train_step_log.csv", STEP_FIELDS, step_row)

            progress.set_postfix_str(
                f"loss={step_row['loss_total']:.4f} "
                f"gaze={step_row['loss_gaze']:.4f} "
                f"dense={step_row['loss_dense']:.4f} "
                f"contrast={step_row['loss_contrast']:.4f} "
                f"alpha={step_row['gate_alpha']:.3f}"
            )

        scheduler.step()

        metrics = evaluate_model(
            model=model.eval(),
            data_loader=val_loader,
            device=device,
            config=config,
            max_batches=int(config.get("eval_max_batches", -1)),
            force_oracle=False,
        )
        model.train()

        epoch_row = {
            "epoch": epoch,
            "train_loss_total": mean_metric(running_total),
            "train_loss_gaze": mean_metric(running_gaze),
            "train_loss_main": mean_metric(running_main),
            "train_loss_dense": mean_metric(running_dense),
            "train_loss_contrast": mean_metric(running_contrast),
            "train_loss_struct": mean_metric(running_struct),
            "train_loss_distill": mean_metric(running_distill),
            **metrics,
            "epoch_time_sec": time.time() - epoch_start,
        }

        metric_name = str(config.get("best_metric", "MinL2_final"))
        current_value = float(epoch_row.get(metric_name, float("nan")))
        mode = str(config.get("best_mode", "min"))
        improved = False
        if not math.isnan(current_value):
            if best_value is None:
                improved = True
            elif mode == "min" and current_value < best_value:
                improved = True
            elif mode == "max" and current_value > best_value:
                improved = True
        if improved:
            best_value = current_value
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_metric": metric_name,
                    "best_value": best_value,
                    "config": config,
                },
                checkpoints_dir / "best.pt",
            )
            save_json(epoch_row, output_dir / "best_metrics.json")

        epoch_row["best_epoch"] = best_epoch
        epoch_row["best_metric_value"] = best_value if best_value is not None else float("nan")

        append_csv_row(output_dir / "epoch_log.csv", EPOCH_FIELDS, epoch_row)
        save_json(epoch_row, output_dir / f"metrics_epoch_{epoch}.json")
        save_json(epoch_row, output_dir / "latest_metrics.json")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_metric": metric_name,
                "best_value": best_value,
                "config": config,
            },
            checkpoints_dir / "latest.pt",
        )
        print(
            f"epoch={epoch} "
            f"AUC_final={epoch_row['AUC_final']:.4f} "
            f"MinL2_final={epoch_row['MinL2_final']:.4f} "
            f"S_text_AUC={epoch_row['S_text_AUC']:.4f} "
            f"oracle={epoch_row['is_oracle_text_correction']} "
            f"best_epoch={best_epoch}"
        )


if __name__ == "__main__":
    main()
