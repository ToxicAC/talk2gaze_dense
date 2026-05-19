"""Prompt construction for semantic text-to-gaze alignment."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence


DEFAULT_PROMPT_TEMPLATES = [
    "the queried person is looking at a {label}",
    "a gaze target of {label}",
    "the attended object is {label}",
    "the object being looked at is {label}",
]

DIRECTION_NAMES = [
    "left",
    "right",
    "up",
    "down",
    "upper-left",
    "upper-right",
    "lower-left",
    "lower-right",
]


def direction_bin(x1: float, y1: float, x2: float, y2: float) -> int:
    """Return an 8-way coarse direction id from point 1 to point 2.

    The image coordinate system follows the usual convention where increasing
    `y` moves downward. The returned ids follow `DIRECTION_NAMES`.
    """

    dx = float(x2) - float(x1)
    dy = float(y2) - float(y1)
    if abs(dx) < 1e-8 and abs(dy) < 1e-8:
        return 1

    angle = math.atan2(-dy, dx)
    sectors = [
        (-math.pi, -7 * math.pi / 8, 0),
        (-7 * math.pi / 8, -5 * math.pi / 8, 6),
        (-5 * math.pi / 8, -3 * math.pi / 8, 3),
        (-3 * math.pi / 8, -math.pi / 8, 7),
        (-math.pi / 8, math.pi / 8, 1),
        (math.pi / 8, 3 * math.pi / 8, 5),
        (3 * math.pi / 8, 5 * math.pi / 8, 2),
        (5 * math.pi / 8, 7 * math.pi / 8, 4),
        (7 * math.pi / 8, math.pi, 0),
    ]
    for start, end, direction_id in sectors:
        if start <= angle < end:
            return direction_id
    return 0


class PromptBuilder:
    """Build label-only prompts without coordinates or pixel-level leakage."""

    def __init__(
        self,
        prompt_mode: str = "mixed",
        templates: Sequence[str] | None = None,
        enable_relation_tokens: bool = False,
    ):
        self.prompt_mode = prompt_mode
        self.templates = list(templates or DEFAULT_PROMPT_TEMPLATES)
        self.enable_relation_tokens = enable_relation_tokens

    def build(self, label: str) -> List[str]:
        """Build one or more prompts for a semantic label."""

        label = str(label).strip() or "other"
        if self.prompt_mode == "object_only":
            return [f"a gaze target of {label}"]
        if self.prompt_mode == "gaze_relation":
            return [f"the queried person is looking at a {label}"]
        if self.prompt_mode == "mixed":
            return [template.format(label=label) for template in self.templates]
        raise ValueError(f"Unsupported prompt_mode: {self.prompt_mode}")

    def build_batch(self, labels: Iterable[str]) -> List[List[str]]:
        """Build prompts for a batch of labels."""

        return [self.build(label) for label in labels]

