"""Run configuration + device/dtype resolution.

Device handling is backend-agnostic: the same code runs on CUDA, MPS, or CPU.
Nothing in the codebase hardcodes ``"mps"`` or ``"cuda"`` outside of the resolvers
below.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import torch


# Map a friendly variant name -> runtime family and defaults.
# FLUX base -> real two-pass CFG (required for masked_cfg), ~50 steps.
# Qwen Image -> true CFG via negative prompt; the Qwen runner reuses the same tool interface.
MODEL_VARIANTS: dict[str, dict[str, Any]] = {
    "base": {
        "family": "flux2_klein",
        "repo_id": "black-forest-labs/FLUX.2-klein-base-4B",
        "is_distilled": False,
        "default_steps": 50,
        "default_guidance": 4.0,
    },
    "base-9b": {  # gated on HF; for A100 evals (`huggingface-cli login` first)
        "family": "flux2_klein",
        "repo_id": "black-forest-labs/FLUX.2-klein-base-9B",
        "is_distilled": False,
        "default_steps": 50,
        "default_guidance": 4.0,
    },
    "distilled": {
        "family": "flux2_klein",
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
        "is_distilled": True,
        "default_steps": 4,
        "default_guidance": 1.0,
    },
    "qwen-image": {
        "family": "qwen_image",
        "repo_id": "Qwen/Qwen-Image",
        "is_distilled": False,
        "default_steps": 50,
        "default_guidance": 4.0,
    },
}


INSPECTION_POINT_PRESETS: dict[str, tuple[float, ...]] = {
    "sparse": (0.72, 0.54, 0.36),
    "standard": (0.72, 0.54, 0.36),
    "dense": (0.84, 0.72, 0.60, 0.48, 0.36, 0.24),
    "very_dense": (0.88, 0.78, 0.68, 0.58, 0.48, 0.38, 0.28, 0.18),
    # Starts branching early, before Qwen locks into strong object/layout priors.
    "from_start_dense": (0.96, 0.88, 0.80, 0.72, 0.64, 0.56, 0.48, 0.40, 0.32),
}


def resolve_device(requested: str | None = None) -> torch.device:
    """Pick a device. ``auto`` => cuda > mps > cpu. Explicit values are honored."""
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(device: torch.device) -> torch.dtype:
    """bfloat16 on cuda/mps, float32 fallback on cpu."""
    if device.type in ("cuda", "mps"):
        return torch.bfloat16
    return torch.float32


def normalize_inspection_points(points: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    cleaned = []
    for p in points:
        p = float(p)
        if not 0.0 < p < 1.0:
            raise ValueError(f"inspection point must be in (0,1), got {p}")
        cleaned.append(round(p, 4))
    return tuple(sorted(set(cleaned), reverse=True))


def parse_inspection_points(spec: str | tuple[float, ...] | list[float]) -> tuple[float, ...]:
    if isinstance(spec, (tuple, list)):
        return normalize_inspection_points(spec)
    key = str(spec).strip().lower()
    if key in INSPECTION_POINT_PRESETS:
        return INSPECTION_POINT_PRESETS[key]
    pts = tuple(float(x) for x in str(spec).split(",") if x.strip())
    return normalize_inspection_points(pts)


@dataclass
class RunConfig:
    prompt: str = "a red bottle standing upright on a wooden table"
    model_variant: str = "qwen-image"
    # Override repo_id only if you want a non-standard checkpoint; otherwise derived from variant.
    repo_id: str | None = None
    device: str = "auto"
    resolution: int = 512  # square; must be divisible by 16 (vae_scale_factor*2)
    width: int | None = None  # optional rectangular canvas override
    height: int | None = None
    num_steps: int | None = None  # None -> variant default
    guidance_scale: float | None = None  # None -> variant default
    seed: int = 0

    # Inspection points in normalized progress (1.0 = noisy start, 0.0 = final image).
    inspection_points: tuple[float, ...] = INSPECTION_POINT_PRESETS["standard"]

    # VLM
    vlm_model: str = "gpt-5-5"
    # The two-pass captioner/planner inspector can keep perception fixed while
    # comparing planner models. Empty means reuse ``vlm_model``.
    vlm_caption_model: str = ""
    vlm_backend: str = "kie_gpt"
    vlm_local_tools_only: bool = False
    vlm_caption_include_target: bool = False
    vlm_preview_size: int = 512  # preview size sent to VLM (larger = better defect localization)
    vlm_reasoning_effort: str = "high"
    vlm_caption_reasoning_effort: str = ""
    # Stable identity for a named policy resolved by an experiment runner.
    vlm_policy_preset: str = ""
    vlm_system_prompt_addendum: str = ""
    vlm_system_prompt_override: str = ""
    # Oracle inspector: hindsight verdicts from the judged baseline of the same
    # (prompt, seed); see control/oracle_inspector.py. Used when vlm_backend == "oracle".
    oracle_verdicts: str = ""
    oracle_box_source: str = "detector"  # detector (OWLv2 on the preview) | heuristic
    oracle_detector_threshold: float = 0.15
    # How the oracle takes an excess instance out: "suppress" (cfg_suppress, historical)
    # or "repaint" (local cfg_repaint toward empty background, object as the negative).
    oracle_removal_mode: str = "suppress"
    # Largest box (fraction of the frame) that removal-by-repaint may clear; above it the
    # oracle falls back to cfg_suppress, because a repaint empties the whole box.
    oracle_repaint_removal_max_area: float = 0.25

    # Inspection points and the last denoising step are decoded regardless.
    preview_stride: int = 1

    # Correction safety
    strength_min: float = 0.1
    strength_max: float = 1.5

    # Optional quality-preservation controls. Defaults preserve the historical
    # trajectory exactly; ablations enable them explicitly.
    tool_cutoff_progress: float = 0.0
    tool_delta_max_ratio: float = 0.0
    # Ablation-only mode: retain schema/numerical validation but remove semantic
    # routing guards and active-intervention caps. The cutoff above still applies.
    unrestricted_direct_cfg: bool = False
    # Narrow ablation switches: disable only the selected controller guards while
    # retaining call caps, late-repaint protection, deduplication, and cutoff.
    allow_early_local_tools: bool = False
    allow_large_repaint: bool = False
    allow_repeated_repaint: bool = False
    # Optional local-only stabilization: bound how long a local guide remains active.
    # Progress decreases from 1 -> 0, so 0.08 is roughly four steps in a 50-step run.
    local_intervention_span: float = 0.0
    local_repaint_min_progress: float = 0.0
    local_max_tool_calls: int = 3
    # ``scheduler_restart`` uses the ordinary generator checkpoint but runs a
    # scheduler-consistent masked denoising branch instead of a one-shot latent mix.
    local_repaint_backend: str = "one_shot"
    # What the scheduler-restart branch is conditioned on. "scene" prepends the whole
    # scene prompt to the local request (historical behaviour); "local" sends only the
    # local request, so the regrowth is not pulled toward whatever the scene implies.
    local_repaint_prompt_mode: str = "scene"
    # Outward-only feather of the repaint mask, in tokens (16 px at 512). Inside the box the
    # mask stays 1; outside it falls linearly to 0 over this distance, so the regrown region
    # blends into real pixels instead of ending on a hard rectangle. 0 keeps the old edge.
    local_repaint_feather_tokens: float = 0.0
    # What the guide that follows the repaint branch pushes toward. "full" pushes toward the
    # local text and away from the negative (historical). "negative_only" only pushes away
    # from the negative, so the ordinary prompt fills the region with scene-consistent detail.
    local_repaint_guide_mode: str = "full"
    # Inspector-facing cfg_repaint omits actuator strengths. These calibrated
    # runtime defaults keep execution consistent across inspector models.
    local_repaint_default_strength: float = 0.95
    local_repaint_default_cfg_strength: float = 1.0
    local_repaint_mask_blur: float = 0.35
    local_repaint_mask_dilate: int = 0
    local_repaint_restart_steps: int = 16
    local_repaint_min_restart_steps: int = 8
    # Keep the ordinary-Qwen continuation identical outside the repaint mask.
    # This prevents global self-attention in later main steps from spreading a
    # successful local branch beyond the inspector-provided box.
    local_repaint_lock_outside: bool = True
    # "harmonic": blend the surroundings into the masked part of the clean estimate before
    # the branch is noised, so a shallow restart does not inherit the object (removal).
    local_repaint_source_fill: str = "none"
    # Save every Nth local denoising x0 estimate; 0 disables subtrajectory frames.
    local_repaint_capture_stride: int = 0

    # Mask softening (in token-grid pixels)
    mask_blur: float = 1.5
    mask_dilate: int = 1

    # CPU offload for big checkpoints on smaller GPUs.
    enable_cpu_offload: bool = False

    output_dir: str = "outputs/run"

    # Resolved at runtime (not user-set)
    _device: torch.device = field(default=None, repr=False, compare=False)
    _dtype: torch.dtype = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.model_variant not in MODEL_VARIANTS:
            raise ValueError(
                f"unknown model_variant={self.model_variant!r}; choose from {list(MODEL_VARIANTS)}"
            )
        spec = MODEL_VARIANTS[self.model_variant]
        if self.repo_id is None:
            self.repo_id = spec["repo_id"]
        if self.num_steps is None:
            self.num_steps = spec["default_steps"]
        if self.guidance_scale is None:
            self.guidance_scale = spec["default_guidance"]
        if self.resolution % 16 != 0:
            raise ValueError(f"resolution must be divisible by 16, got {self.resolution}")
        for name, value in (("width", self.width), ("height", self.height)):
            if value is not None and value % 16 != 0:
                raise ValueError(f"{name} must be divisible by 16, got {value}")
        self.inspection_points = normalize_inspection_points(self.inspection_points)
        if self.preview_stride < 1:
            raise ValueError(f"preview_stride must be >= 1, got {self.preview_stride}")
        if not 0.0 <= self.tool_cutoff_progress < 1.0:
            raise ValueError(
                f"tool_cutoff_progress must be in [0,1), got {self.tool_cutoff_progress}"
            )
        if self.tool_delta_max_ratio < 0.0:
            raise ValueError(
                f"tool_delta_max_ratio must be >= 0, got {self.tool_delta_max_ratio}"
            )
        if self.local_intervention_span < 0.0:
            raise ValueError("local_intervention_span must be >= 0")
        if not 0.0 <= self.local_repaint_min_progress <= 1.0:
            raise ValueError("local_repaint_min_progress must be in [0, 1]")
        if self.local_max_tool_calls < 1:
            raise ValueError("local_max_tool_calls must be >= 1")
        if self.local_repaint_backend not in {"one_shot", "scheduler_restart"}:
            raise ValueError("local_repaint_backend must be one_shot or scheduler_restart")
        if self.local_repaint_feather_tokens < 0:
            raise ValueError("local_repaint_feather_tokens must be >= 0")
        if self.oracle_removal_mode not in {"suppress", "repaint"}:
            raise ValueError("oracle_removal_mode must be suppress or repaint")
        if self.local_repaint_guide_mode not in {"full", "negative_only", "none", "away_from_scene"}:
            raise ValueError("local_repaint_guide_mode must be full, negative_only or none")
        if self.local_repaint_source_fill not in {"none", "harmonic"}:
            raise ValueError("local_repaint_source_fill must be none or harmonic")
        if self.local_repaint_prompt_mode not in {"scene", "local"}:
            raise ValueError("local_repaint_prompt_mode must be scene or local")
        if self.local_repaint_default_strength <= 0.0:
            raise ValueError("local_repaint_default_strength must be > 0")
        if self.local_repaint_default_cfg_strength <= 0.0:
            raise ValueError("local_repaint_default_cfg_strength must be > 0")
        if self.local_repaint_mask_blur < 0.0:
            raise ValueError("local_repaint_mask_blur must be >= 0")
        if self.local_repaint_mask_dilate < 0:
            raise ValueError("local_repaint_mask_dilate must be >= 0")
        if self.local_repaint_restart_steps < 2:
            raise ValueError("local_repaint_restart_steps must be >= 2")
        if not 2 <= self.local_repaint_min_restart_steps <= self.local_repaint_restart_steps:
            raise ValueError(
                "local_repaint_min_restart_steps must be in [2, local_repaint_restart_steps]"
            )
        if self.local_repaint_capture_stride < 0:
            raise ValueError("local_repaint_capture_stride must be >= 0")
        self._device = resolve_device(self.device)
        self._dtype = resolve_dtype(self._device)

    @property
    def is_distilled(self) -> bool:
        return MODEL_VARIANTS[self.model_variant]["is_distilled"]

    @property
    def model_family(self) -> str:
        return MODEL_VARIANTS[self.model_variant]["family"]

    @property
    def is_qwen_image(self) -> bool:
        return self.model_family == "qwen_image"

    @property
    def is_mps(self) -> bool:
        return self._device.type == "mps"

    @property
    def torch_device(self) -> torch.device:
        return self._device

    @property
    def torch_dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def image_width(self) -> int:
        return self.width or self.resolution

    @property
    def image_height(self) -> int:
        return self.height or self.resolution

    @property
    def token_width(self) -> int:
        return self.image_width // 16

    @property
    def token_height(self) -> int:
        return self.image_height // 16

    def to_json(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        d["resolved_device"] = str(self._device)
        d["resolved_dtype"] = str(self._dtype)
        d["is_distilled"] = self.is_distilled
        d["model_family"] = self.model_family
        d["image_width"] = self.image_width
        d["image_height"] = self.image_height
        d["token_width"] = self.token_width
        d["token_height"] = self.token_height
        return d
