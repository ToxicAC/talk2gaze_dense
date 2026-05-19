"""Precompute CLIP prompt embeddings for Talk2Gaze-Dense label prompts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import ensure_dir, load_json
from talk2gaze_dense.data.prompt_builder import PromptBuilder
from talk2gaze_dense.models.clip_text_bank import CLIPTextBank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=str, required=True)
    parser.add_argument("--clip_text_embeddings", type=str, default="")
    parser.add_argument("--clip_model", type=str, default="ViT-B/16")
    parser.add_argument("--prompt_mode", type=str, default="mixed")
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vocab = load_json(args.vocab)
    id_to_label = {int(idx): label for idx, label in vocab["id_to_label"].items()}
    label_ids = sorted(id_to_label)
    labels = [id_to_label[idx] for idx in label_ids]

    prompt_builder = PromptBuilder(prompt_mode=args.prompt_mode)
    prompt_texts = [prompt_builder.build(label) for label in labels]

    bank = CLIPTextBank(
        vocab_path=args.vocab,
        clip_text_embeddings=args.clip_text_embeddings or None,
        prompt_cache=None,
        clip_model=args.clip_model,
        text_source="clip",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_id_tensor = torch.tensor(label_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        text_embeddings = bank.encode_prompts(prompt_texts, label_id_tensor, device).cpu()

    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    torch.save(
        {
            "label_ids": label_ids,
            "label_texts": labels,
            "prompt_mode": args.prompt_mode,
            "templates": prompt_builder.templates,
            "text_embeddings": text_embeddings,
            "clip_model": args.clip_model,
            "other_id": vocab.get("other_id"),
        },
        output_path,
    )
    print(f"saved prompt cache to {output_path}")


if __name__ == "__main__":
    main()
