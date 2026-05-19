"""CLIP prompt encoding and label-bank helpers for Talk2Gaze-Dense."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaze_text_align.utils.common import load_json
from gaze_text_align.utils.env import ensure_repo_paths

ensure_repo_paths()
import clip  # noqa: E402


class CLIPTextBank(nn.Module):
    """Provide prompt encodings and full-vocabulary label embeddings.

    The class supports three sources:
    - `clip`: frozen CLIP text embeddings
    - `random`: deterministic frozen random label embeddings
    - `learnable`: trainable label embeddings
    """

    def __init__(
        self,
        vocab_path: str,
        clip_text_embeddings: str | None = None,
        prompt_cache: str | None = None,
        clip_model: str = "ViT-B/16",
        text_source: str = "clip",
        freeze: bool = True,
    ):
        super().__init__()
        vocab = load_json(vocab_path)
        self.id_to_label = {int(idx): label for idx, label in vocab["id_to_label"].items()}
        self.label_to_id = {label: idx for idx, label in self.id_to_label.items()}
        self.other_id = vocab.get("other_id")
        self.clip_model_name = clip_model
        self.text_source = text_source
        self.freeze = freeze
        self._clip_model = None

        bank_embeddings = None
        self.prompt_cache_mode = None
        if clip_text_embeddings:
            payload = torch.load(clip_text_embeddings, map_location="cpu")
            bank_embeddings = payload["text_embeddings"].float()
        if prompt_cache:
            cache_payload = torch.load(prompt_cache, map_location="cpu")
            self.prompt_cache_mode = cache_payload.get("prompt_mode")
            self.register_buffer("prompt_cache_embeddings", F.normalize(cache_payload["text_embeddings"].float(), dim=1))
            self.prompt_cache_label_ids = [int(idx) for idx in cache_payload["label_ids"]]
            self._prompt_cache_index = {label_id: i for i, label_id in enumerate(self.prompt_cache_label_ids)}
        else:
            self.prompt_cache_embeddings = None
            self.prompt_cache_label_ids = []
            self._prompt_cache_index = {}

        if bank_embeddings is None:
            bank_embeddings = torch.randn(len(self.id_to_label), 512)
        bank_embeddings = F.normalize(bank_embeddings, dim=1)
        self.output_dim = int(bank_embeddings.shape[1])
        self.num_classes = int(bank_embeddings.shape[0])

        if text_source == "clip":
            self.register_buffer("label_bank_embeddings", bank_embeddings)
            self.label_embedding_table = None
        elif text_source == "random":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(2026)
            random_bank = F.normalize(torch.randn(bank_embeddings.shape, generator=generator), dim=1)
            self.register_buffer("label_bank_embeddings", random_bank)
            self.label_embedding_table = None
        elif text_source == "learnable":
            self.label_embedding_table = nn.Embedding(self.num_classes, self.output_dim)
            with torch.no_grad():
                self.label_embedding_table.weight.copy_(bank_embeddings)
            self.label_bank_embeddings = None
        else:
            raise ValueError(f"Unsupported text_source: {text_source}")

    def _get_clip_model(self, device: torch.device):
        if self._clip_model is None:
            model, _ = clip.load(self.clip_model_name, device="cpu", jit=False)
            if self.freeze:
                model.eval()
                for parameter in model.parameters():
                    parameter.requires_grad = False
            self._clip_model = model
        return self._clip_model.to(device)

    def _encode_flat_prompts(self, prompts: Sequence[str], device: torch.device) -> torch.Tensor:
        tokens = clip.tokenize(list(prompts), truncate=True).to(device)
        model = self._get_clip_model(device)
        if any(parameter.requires_grad for parameter in model.parameters()):
            embeddings = model.encode_text(tokens).float()
        else:
            with torch.no_grad():
                embeddings = model.encode_text(tokens).float()
        return F.normalize(embeddings, dim=1)

    def _lookup_table(self, label_ids: torch.Tensor) -> torch.Tensor:
        if self.text_source == "learnable":
            return self.label_embedding_table(label_ids)
        if self.label_bank_embeddings is None:
            raise RuntimeError("Label bank embeddings are unavailable")
        return self.label_bank_embeddings[label_ids]

    def get_label_bank(self, device: torch.device) -> torch.Tensor:
        """Return full-vocabulary source embeddings before adapter projection."""

        if self.text_source == "learnable":
            return F.normalize(self.label_embedding_table.weight, dim=1)
        if self.prompt_cache_embeddings is not None:
            bank = torch.zeros((self.num_classes, self.output_dim), dtype=torch.float32)
            for label_id in range(self.num_classes):
                if label_id in self._prompt_cache_index:
                    bank[label_id] = self.prompt_cache_embeddings[self._prompt_cache_index[label_id]]
                else:
                    bank[label_id] = self.label_bank_embeddings[label_id]
            return F.normalize(bank.to(device), dim=1)
        return F.normalize(self.label_bank_embeddings.to(device), dim=1)

    def encode_prompts(
        self,
        prompt_texts_batch: Sequence[Sequence[str]] | None,
        label_ids: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode a batch of prompts or label ids into source text embeddings."""

        if self.text_source in {"random", "learnable"}:
            if label_ids is None:
                raise ValueError(f"text_source='{self.text_source}' requires semantic label ids")
            return F.normalize(self._lookup_table(label_ids.to(device)), dim=1)

        if label_ids is not None and self.prompt_cache_embeddings is not None:
            embeddings = []
            for label_id in label_ids.detach().cpu().tolist():
                cache_index = self._prompt_cache_index.get(int(label_id))
                if cache_index is None:
                    embeddings.append(self.get_label_bank(device)[int(label_id)])
                else:
                    embeddings.append(self.prompt_cache_embeddings[cache_index].to(device))
            return F.normalize(torch.stack(embeddings, dim=0), dim=1)

        if prompt_texts_batch is None:
            if label_ids is None:
                raise ValueError("Either prompt_texts_batch or label_ids must be provided")
            return F.normalize(self._lookup_table(label_ids.to(device)), dim=1)

        flat_prompts: List[str] = []
        counts: List[int] = []
        for prompt_texts in prompt_texts_batch:
            prompts = [str(prompt).strip() for prompt in prompt_texts if str(prompt).strip()]
            if not prompts:
                prompts = ["a gaze target of other"]
            counts.append(len(prompts))
            flat_prompts.extend(prompts)

        flat_embeddings = self._encode_flat_prompts(flat_prompts, device)
        chunks: List[torch.Tensor] = []
        cursor = 0
        for count in counts:
            chunks.append(flat_embeddings[cursor : cursor + count].mean(dim=0))
            cursor += count
        return F.normalize(torch.stack(chunks, dim=0), dim=1)

    def label_name(self, label_id: int) -> str:
        return self.id_to_label.get(int(label_id), str(int(label_id)))

    @staticmethod
    def random_text_from_string(text: str, dim: int, device: torch.device) -> torch.Tensor:
        """Deterministic random embedding helper used for debugging."""

        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        embedding = torch.randn(dim, generator=generator, dtype=torch.float32)
        return F.normalize(embedding, dim=0).to(device)

