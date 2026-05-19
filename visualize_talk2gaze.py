"""Visualization helpers and CLI for Talk2Gaze-Dense predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.datasets.gazefollow_text import build_gazelle_transform
from gaze_text_align.utils.common import ensure_dir, load_yaml
from gaze_text_align.utils.env import ensure_repo_paths

from talk2gaze_dense.eval_talk2gaze import build_model, load_checkpoint

ensure_repo_paths()
from gazelle.utils import visualize_heatmap  # noqa: E402


def _to_pil_image(image_tensor: torch.Tensor) -> Image.Image:
    image = image_tensor.detach().cpu().clone()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0.0, 1.0)
    image = (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(image)


def parse_head_bboxes(head_bboxes: str) -> List[List[int]]:
    boxes = []
    for item in head_bboxes.split(";"):
        item = item.strip()
        if not item:
            continue
        coords = [int(part.strip()) for part in item.split(",")]
        if len(coords) != 4:
            raise ValueError("Each head bbox must be xmin,ymin,xmax,ymax")
        boxes.append(coords)
    if not boxes:
        raise ValueError("No valid head boxes were provided")
    return boxes


def draw_points(image: Image.Image, points_xy: Iterable[Sequence[float]], color: str) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    for x_coord, y_coord in points_xy:
        draw.ellipse([x_coord - 4, y_coord - 4, x_coord + 4, y_coord + 4], fill=color, outline=color)
    return output


def draw_label(image: Image.Image, lines: Sequence[str]) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    box_height = 20 + 16 * len(lines)
    box_width = max(160, 8 * max(len(line) for line in lines))
    draw.rectangle([4, 4, 8 + box_width, 4 + box_height], fill=(0, 0, 0, 180))
    for index, line in enumerate(lines):
        draw.text((10, 10 + 16 * index), line, fill="white")
    return output


def heatmap_peak_xy(heatmap: torch.Tensor, width: int, height: int) -> tuple[float, float]:
    flat_index = int(heatmap.detach().cpu().flatten().argmax().item())
    heat_h, heat_w = heatmap.shape[-2:]
    y_idx = flat_index // heat_w
    x_idx = flat_index % heat_w
    x_coord = (x_idx + 0.5) / heat_w * width
    y_coord = (y_idx + 0.5) / heat_h * height
    return x_coord, y_coord


def save_talk2gaze_panel(
    image_tensor: torch.Tensor,
    head_bbox_norm: Sequence[float],
    heatmap_main: torch.Tensor,
    heatmap_final: torch.Tensor,
    s_text: Optional[torch.Tensor],
    s_student: Optional[torch.Tensor],
    output_path: str | Path,
    title_lines: Sequence[str],
    gt_points_norm: Optional[Sequence[Sequence[float]]] = None,
) -> None:
    image = _to_pil_image(image_tensor)
    width, height = image.size
    gt_points_xy = []
    if gt_points_norm:
        gt_points_xy = [(float(point[0]) * width, float(point[1]) * height) for point in gt_points_norm]

    panels = []
    for name, heatmap in [
        ("H_main", heatmap_main),
        ("S_text", s_text),
        ("S_student", s_student),
        ("H_final", heatmap_final),
    ]:
        if heatmap is None:
            continue
        overlay = visualize_heatmap(image, heatmap, head_bbox_norm)
        overlay = draw_points(overlay, [heatmap_peak_xy(heatmap, width, height)], color="yellow")
        if gt_points_xy:
            overlay = draw_points(overlay, gt_points_xy, color="red")
        panels.append(draw_label(overlay, [name, *title_lines]))

    if not panels:
        return

    merged = Image.new("RGBA", (panels[0].width * len(panels), panels[0].height))
    for index, panel in enumerate(panels):
        merged.paste(panel, (index * panel.width, 0))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.convert("RGB").save(output_path)


def load_runtime_config(config_path: Optional[str], checkpoint_path: str) -> Dict[str, object]:
    if config_path:
        return load_yaml(config_path)
    default_config = Path(checkpoint_path).resolve().parents[1] / "config.yaml"
    return load_yaml(default_config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--head_bboxes", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    config = load_runtime_config(args.config, args.checkpoint)
    output_dir = ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    image = Image.open(args.image).convert("RGB")
    width, height = image.size
    transform = build_gazelle_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)

    boxes_xyxy = parse_head_bboxes(args.head_bboxes)
    boxes_norm = [[[x1 / width, y1 / height, x2 / width, y2 / height] for x1, y1, x2, y2 in boxes_xyxy]]
    correction_source = "student" if str(config.get("mode", "")) == "student_distill" else "none"

    with torch.no_grad():
        outputs = model(
            images=image_tensor,
            head_bboxes=boxes_norm,
            semantic_label_ids=None,
            prompt_texts=None,
            gaze_heatmap_gt=None,
            relation_direction_ids=None,
            pooling_source="pred",
            correction_source=correction_source,
        )

    predictions = []
    text_predictions = model.topk_labels(outputs["text_logits"]) if outputs.get("text_logits") is not None else []
    for head_idx, bbox_norm in enumerate(boxes_norm[0]):
        heatmap_main = outputs["heatmap_main"][0][head_idx].detach().cpu()
        heatmap_final = outputs["heatmap_final"][0][head_idx].detach().cpu()
        s_text = None
        if outputs.get("s_text") is not None:
            s_text = torch.sigmoid(outputs["s_text"][0][head_idx].detach().cpu())
        s_student = None
        if outputs.get("student_map") is not None:
            s_student = torch.sigmoid(outputs["student_map"][0][head_idx].detach().cpu())
        pred_x, pred_y = heatmap_peak_xy(heatmap_final, width, height)
        label_pred = text_predictions[head_idx] if head_idx < len(text_predictions) else {
            "top1_label": "other",
            "top1_score": float("nan"),
            "top3_labels": [],
            "top3_scores": [],
            "is_other": False,
        }
        predictions.append(
            {
                "path": args.image,
                "head_id": head_idx,
                "bbox": boxes_xyxy[head_idx],
                "pred_x": pred_x,
                "pred_y": pred_y,
                "pred_x_norm": pred_x / width,
                "pred_y_norm": pred_y / height,
                "top1_label": label_pred["top1_label"],
                "top1_score": label_pred["top1_score"],
                "top3_labels": label_pred["top3_labels"],
                "top3_scores": label_pred["top3_scores"],
                "is_other": label_pred["is_other"],
                "used_semantic_correction": correction_source != "none",
                "gate_alpha": float(model.gate_alpha.detach().cpu().item()),
            }
        )
        save_talk2gaze_panel(
            image_tensor=image_tensor[0].detach().cpu(),
            head_bbox_norm=bbox_norm,
            heatmap_main=heatmap_main,
            heatmap_final=heatmap_final,
            s_text=s_text,
            s_student=s_student,
            output_path=output_dir / f"head_{head_idx:02d}.jpg",
            title_lines=[
                f"head={head_idx}",
                f"top1={label_pred['top1_label']}",
                f"corr={correction_source}",
            ],
        )

    with (output_dir / "predictions.json").open("w") as handle:
        json.dump(predictions, handle, indent=2)
    print(f"saved {len(predictions)} visualization panels to {output_dir}")


if __name__ == "__main__":
    main()

