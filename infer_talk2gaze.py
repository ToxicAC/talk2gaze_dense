"""Inference entrypoint for Talk2Gaze-Dense."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--head_bboxes", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "visualize_talk2gaze.py"),
        "--checkpoint",
        args.checkpoint,
        "--image",
        args.image,
        "--head_bboxes",
        args.head_bboxes,
        "--output_dir",
        args.output_dir,
    ]
    if args.config:
        command.extend(["--config", args.config])
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
