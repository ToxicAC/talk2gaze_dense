"""Collect Talk2Gaze-Dense experiment metrics into a CSV table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "experiment",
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
    "S_student_AUC",
    "S_student_AvgL2",
    "S_student_MinL2",
    "text_pos_mean",
    "text_neg_mean",
    "text_margin",
    "dense_loss",
    "contrastive_loss",
    "structure_loss",
    "distill_loss",
    "positive_similarity",
    "negative_similarity",
    "gate_alpha",
    "is_oracle_text_correction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments_dir", type=str, default="experiments_talk2gaze")
    parser.add_argument("--output", type=str, default="results_talk2gaze.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments_dir = Path(args.experiments_dir)
    rows = []
    for experiment_dir in sorted(experiments_dir.glob("*")):
        metrics_path = experiment_dir / "latest_metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open("r") as handle:
            metrics = json.load(handle)
        row = {"experiment": experiment_dir.name}
        for field in FIELDS[1:]:
            row[field] = metrics.get(field)
        rows.append(row)

    with Path(args.output).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
