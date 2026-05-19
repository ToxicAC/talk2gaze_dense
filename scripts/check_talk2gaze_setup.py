"""Check that Talk2Gaze-Dense inputs are present and mutually consistent."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--val_json", type=str, required=True)
    parser.add_argument("--test_json", type=str, required=True)
    parser.add_argument("--vocab", type=str, required=True)
    parser.add_argument("--clip_text_embeddings", type=str, required=True)
    return parser.parse_args()


def summarize_json(path: str) -> dict[str, object]:
    samples = load_json(path)
    gaze_counts = [len(sample.get("gaze_norm", [])) for sample in samples]
    label_counter = Counter(sample.get("semantic_label", "other") for sample in samples)
    return {
        "num_samples": len(samples),
        "min_gaze_annotations": min(gaze_counts) if gaze_counts else 0,
        "max_gaze_annotations": max(gaze_counts) if gaze_counts else 0,
        "mean_gaze_annotations": sum(gaze_counts) / len(gaze_counts) if gaze_counts else 0.0,
        "top_labels": label_counter.most_common(10),
        "example_keys": sorted(samples[0].keys()) if samples else [],
    }


def main() -> None:
    args = parse_args()
    for path in [args.train_json, args.val_json, args.test_json, args.vocab, args.clip_text_embeddings]:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    train_summary = summarize_json(args.train_json)
    val_summary = summarize_json(args.val_json)
    test_summary = summarize_json(args.test_json)
    vocab = load_json(args.vocab)
    clip_payload = torch.load(args.clip_text_embeddings, map_location="cpu")

    print("train:", train_summary)
    print("val:", val_summary)
    print("test:", test_summary)
    print("vocab_num_classes:", len(vocab.get("id_to_label", {})))
    print("other_id:", vocab.get("other_id"))
    print("clip_embedding_shape:", tuple(clip_payload["text_embeddings"].shape))
    if int(test_summary["max_gaze_annotations"]) <= 1:
        print("WARNING: test set keeps only one gaze annotation per sample; Avg L2 and Min L2 will match.")


if __name__ == "__main__":
    main()

