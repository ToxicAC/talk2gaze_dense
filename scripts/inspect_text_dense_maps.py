"""Quickly inspect text and student maps for a few validation samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import ensure_dir, load_yaml
from talk2gaze_dense.data.semgaze_dataset import Talk2GazeSemGazeDataset, collate_talk2gaze
from talk2gaze_dense.eval_talk2gaze import build_model, load_checkpoint, mode_correction_source, mode_uses_text
from talk2gaze_dense.visualize_talk2gaze import save_talk2gaze_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    output_dir = ensure_dir(args.output_dir)

    dataset = Talk2GazeSemGazeDataset(
        image_root=str(config["data_root"]),
        json_path=args.split_json,
        prompt_mode=str(config.get("prompt_mode", "mixed")),
        augment=False,
        enable_relation_tokens=bool(config.get("enable_relation_tokens", False)),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_talk2gaze)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    correction_source = mode_correction_source(str(config.get("mode", "baseline")))
    use_text = mode_uses_text(str(config.get("mode", "baseline")), config)

    records = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= args.num_samples:
                break
            outputs = model(
                images=batch["images"].to(device),
                head_bboxes=batch["head_bboxes"],
                semantic_label_ids=batch["semantic_label_ids"].to(device) if use_text else None,
                prompt_texts=batch["prompt_texts"] if use_text else None,
                gaze_heatmap_gt=batch["gaze_heatmaps"].to(device),
                relation_direction_ids=batch["relation_direction_ids"].to(device) if bool(config.get("enable_relation_tokens", False)) else None,
                pooling_source="pred",
                correction_source=correction_source,
            )

            text_pred = model.topk_labels(outputs["text_logits"])[0] if outputs.get("text_logits") is not None else None
            panel_path = output_dir / f"sample_{batch_idx:03d}.jpg"
            save_talk2gaze_panel(
                image_tensor=batch["images"][0],
                head_bbox_norm=batch["head_bbox_norm"][0].tolist(),
                heatmap_main=outputs["heatmap_main_tensor"][0].detach().cpu(),
                heatmap_final=outputs["heatmap_final_tensor"][0].detach().cpu(),
                s_text=torch.sigmoid(outputs["s_text_tensor"][0].detach().cpu()) if outputs.get("s_text_tensor") is not None else None,
                s_student=torch.sigmoid(outputs["student_map_tensor"][0].detach().cpu()) if outputs.get("student_map_tensor") is not None else None,
                output_path=panel_path,
                title_lines=[
                    f"label={batch['semantic_labels'][0]}",
                    f"top1={text_pred['top1_label']}" if text_pred else "top1=n/a",
                ],
                gt_points_norm=batch["gaze_points_norm"][0].tolist(),
            )
            records.append(
                {
                    "image_path": batch["image_paths"][0],
                    "semantic_label": batch["semantic_labels"][0],
                    "prompt_texts": batch["prompt_texts"][0],
                    "panel": str(panel_path),
                }
            )

    with (output_dir / "inspect_records.json").open("w") as handle:
        json.dump(records, handle, indent=2)
    print(f"saved {len(records)} inspection panels to {output_dir}")


if __name__ == "__main__":
    main()
