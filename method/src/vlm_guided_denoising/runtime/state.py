"""Per-step state yielded by the denoising runners."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

    from vlm_guided_denoising.control.schemas import VLMReport


@dataclass
class StepState:
    step: int
    total_steps: int
    progress: float
    sigma: float
    is_inspection: bool = False
    preview: "Image.Image | None" = None
    post_repaint_preview: "Image.Image | None" = None
    repaint_delta_preview: "Image.Image | None" = None
    repaint_subtrajectory_previews: list = field(default_factory=list)
    repaint_metrics: dict = field(default_factory=dict)
    report: "VLMReport | None" = None
    active_interventions: list = field(default_factory=list)  # list[dict] describe()
    new_interventions: list = field(default_factory=list)  # list[dict] describe()
    final: "Image.Image | None" = None
    elapsed_s: float = 0.0
    runtime_metrics: dict = field(default_factory=dict)
    vlm_usage: dict = field(default_factory=dict)
    vlm_credits_consumed: float = 0.0
