"""Main model for Talk2Gaze-Dense experiments."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaze_text_align.utils.env import ensure_repo_paths

from .clip_text_bank import CLIPTextBank
from .dense_alignment import DenseAlignmentHead
from .gazelle_feature_wrapper import GazelleFeatureWrapper
from .student_correction import StudentCorrectionHead
from .text_to_gaze_adapter import TextToGazeAdapter

ensure_repo_paths()
import gazelle.utils as gazelle_utils  # noqa: E402


class Talk2GazeDenseModel(nn.Module):
    """Gazelle localization plus Talk2DINO-style text-to-dense alignment."""

    def __init__(
        self,
        model_name: str = "gazelle_dinov2_vitb14",
        freeze_backbone: bool = True,
        head_prompt_mode: str = "early",
        gazelle_ckpt: str | None = None,
        vocab: str = "",
        clip_text_embeddings: str | None = None,
        prompt_cache: str | None = None,
        clip_model: str = "ViT-B/16",
        text_source: str = "clip",
        adapter_type: str = "nonlinear",
        align_dim: int | None = None,
        enable_text_branch: bool = True,
        enable_student_head: bool = False,
        enable_relation_tokens: bool = False,
        relation_dim: int = 32,
        semantic_other_threshold: float | None = None,
        gate_init: float = 0.0,
    ):
        super().__init__()
        self.gazelle_wrapper = GazelleFeatureWrapper(
            model_name=model_name,
            freeze_backbone=freeze_backbone,
            head_prompt_mode=head_prompt_mode,
            gazelle_ckpt=gazelle_ckpt,
        )
        self.feature_dim = int(self.gazelle_wrapper.feature_dim)
        self.align_dim = int(align_dim or self.feature_dim)
        self.enable_text_branch = enable_text_branch
        self.enable_student_head = enable_student_head
        self.enable_relation_tokens = enable_relation_tokens
        self.semantic_other_threshold = semantic_other_threshold

        self.text_bank: Optional[CLIPTextBank] = None
        self.text_adapter: Optional[TextToGazeAdapter] = None
        self.dense_head: Optional[DenseAlignmentHead] = None
        self.logit_scale = nn.Parameter(torch.tensor(10.0).log())

        if enable_text_branch:
            self.text_bank = CLIPTextBank(
                vocab_path=vocab,
                clip_text_embeddings=clip_text_embeddings,
                prompt_cache=prompt_cache,
                clip_model=clip_model,
                text_source=text_source,
                freeze=True,
            )
            self.text_adapter = TextToGazeAdapter(
                input_dim=self.text_bank.output_dim,
                output_dim=self.align_dim,
                adapter_type=adapter_type,
            )
            self.dense_head = DenseAlignmentHead(
                feature_dim=self.feature_dim,
                align_dim=self.align_dim,
            )

        self.student_head: Optional[StudentCorrectionHead] = None
        if enable_student_head:
            self.student_head = StudentCorrectionHead(self.feature_dim)

        self.gate_alpha = nn.Parameter(torch.tensor(float(gate_init)))

        if enable_relation_tokens:
            self.relation_embedding = nn.Embedding(8, relation_dim)
            self.relation_fuser = nn.Sequential(
                nn.Linear(self.align_dim + relation_dim, self.align_dim),
                nn.GELU(),
                nn.LayerNorm(self.align_dim),
            )
        else:
            self.relation_embedding = None
            self.relation_fuser = None

    def _apply_relation_tokens(
        self,
        q_text: torch.Tensor,
        relation_direction_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.enable_relation_tokens:
            return q_text
        if relation_direction_ids is None:
            raise ValueError("Relation tokens were enabled, but relation_direction_ids were not provided")
        relation = self.relation_embedding(relation_direction_ids.to(q_text.device))
        fused = self.relation_fuser(torch.cat([q_text, relation], dim=1))
        return F.normalize(fused, dim=1)

    def _label_bank_queries(self, device: torch.device) -> torch.Tensor:
        if self.text_bank is None or self.text_adapter is None:
            raise RuntimeError("Text branch is disabled")
        bank = self.text_bank.get_label_bank(device)
        return self.text_adapter(bank)

    def _split_if_needed(
        self,
        tensor: Optional[torch.Tensor],
        num_people_per_image: Sequence[int],
    ) -> Optional[Sequence[torch.Tensor]]:
        if tensor is None:
            return None
        return gazelle_utils.split_tensors(tensor, num_people_per_image)

    def forward(
        self,
        images: torch.Tensor,
        head_bboxes: Sequence[Sequence[Sequence[float]]],
        semantic_label_ids: Optional[torch.Tensor] = None,
        prompt_texts: Optional[Sequence[Sequence[str]]] = None,
        gaze_heatmap_gt: Optional[torch.Tensor] = None,
        relation_direction_ids: Optional[torch.Tensor] = None,
        pooling_source: str = "gt",
        correction_source: str = "none",
    ) -> Dict[str, object]:
        """Run main gaze localization and optional text/student dense alignment."""

        base_outputs = self.gazelle_wrapper(images=images, head_bboxes=head_bboxes)
        heatmap_main = base_outputs["heatmap_main_tensor"]
        f_head = base_outputs["f_head"]
        num_people_per_image = base_outputs["num_people_per_image"]
        out_hw = tuple(heatmap_main.shape[-2:])

        q_text = None
        s_text = None
        z_visual = None
        text_logits = None
        student_map = None
        used_correction = None

        if self.enable_text_branch:
            if self.text_bank is None or self.text_adapter is None or self.dense_head is None:
                raise RuntimeError("Text branch was enabled without its required modules")
            source_text = self.text_bank.encode_prompts(prompt_texts, semantic_label_ids, images.device)
            q_text = self.text_adapter(source_text)
            q_text = self._apply_relation_tokens(q_text, relation_direction_ids)
            s_text_lowres = self.dense_head.similarity_map(f_head, q_text)
            s_text = self.dense_head.resize_map(s_text_lowres, out_hw)

            if pooling_source == "gt" and gaze_heatmap_gt is not None:
                pool_heatmap = gaze_heatmap_gt
            else:
                pool_heatmap = heatmap_main.detach()
            z_visual = self.dense_head.pool_visual(f_head, pool_heatmap)

            label_bank_queries = self._label_bank_queries(images.device)
            text_logits = self.logit_scale.exp().clamp(max=100.0) * (z_visual @ label_bank_queries.t())

        if self.enable_student_head:
            if self.student_head is None:
                raise RuntimeError("Student head was enabled without a module")
            student_lowres = self.student_head(f_head)
            student_map = F.interpolate(
                student_lowres.unsqueeze(1),
                size=out_hw,
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

        if correction_source == "text" and s_text is not None:
            used_correction = s_text
        elif correction_source == "student" and student_map is not None:
            used_correction = student_map

        if used_correction is None:
            heatmap_final = heatmap_main
        else:
            main_logits = torch.logit(heatmap_main.clamp(1e-5, 1.0 - 1e-5))
            heatmap_final = torch.sigmoid(main_logits + self.gate_alpha * used_correction)

        return {
            "heatmap_main": base_outputs["heatmap_main"],
            "heatmap_main_tensor": heatmap_main,
            "heatmap_final": gazelle_utils.split_tensors(heatmap_final, num_people_per_image),
            "heatmap_final_tensor": heatmap_final,
            "f_head": f_head,
            "q_text": q_text,
            "s_text": self._split_if_needed(s_text, num_people_per_image),
            "s_text_tensor": s_text,
            "visual_pooled": z_visual,
            "text_logits": text_logits,
            "student_map": self._split_if_needed(student_map, num_people_per_image),
            "student_map_tensor": student_map,
            "gate_alpha": self.gate_alpha.detach(),
            "num_people_per_image": num_people_per_image,
            "inout_logits": base_outputs.get("inout_logits"),
            "inout_prob": base_outputs.get("inout_prob"),
        }

    def topk_labels(self, text_logits: torch.Tensor, k: int = 3) -> list[dict[str, object]]:
        """Convert label logits into readable top-k predictions."""

        if self.text_bank is None:
            raise RuntimeError("Text branch is disabled")
        probs = torch.softmax(text_logits, dim=1)
        top_scores, top_ids = probs.topk(min(k, probs.shape[1]), dim=1)
        predictions = []
        for row_scores, row_ids in zip(top_scores, top_ids):
            labels = [self.text_bank.label_name(int(idx)) for idx in row_ids.detach().cpu()]
            scores = [float(score) for score in row_scores.detach().cpu()]
            top1_id = int(row_ids[0].detach().cpu())
            top1_score = float(row_scores[0].detach().cpu())
            is_other = self.text_bank.other_id is not None and top1_id == int(self.text_bank.other_id)
            if self.semantic_other_threshold is not None and top1_score < self.semantic_other_threshold:
                is_other = True
                if self.text_bank.other_id is not None:
                    labels[0] = self.text_bank.label_name(int(self.text_bank.other_id))
            predictions.append(
                {
                    "top1_label": labels[0],
                    "top1_score": top1_score,
                    "top3_labels": labels,
                    "top3_scores": scores,
                    "is_other": is_other,
                }
            )
        return predictions

