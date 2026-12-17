"""Direct CFG controller for the simplified VLM tool API.

The VLM sees only direct denoising actions:
- cfg_push: local CFG delta inside a region
- cfg_repaint: local re-noise plus local CFG regrowth
- cfg_global: global CFG delta
- no_op: explicit abstention

This controller deliberately avoids benchmark-specific routing. It only validates,
clamps, resolves masks, and compiles each direct action to the existing primitive
interventions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vlm_guided_denoising.control.masks import BoxMaskProvider, MaskProvider
from vlm_guided_denoising.control.schemas import (
    CFGGlobalArgs,
    CFGPushArgs,
    CFGRepaintArgs,
    CFGSuppressArgs,
    NoOpArgs,
    VLMReport,
)
from vlm_guided_denoising.runtime.config import RunConfig
from vlm_guided_denoising.tools import (
    GlobalCFGDeltaIntervention,
    Intervention,
    LocalRepaintIntervention,
    SchedulerRepaintIntervention,
    MaskedCFGIntervention,
)

if TYPE_CHECKING:
    from vlm_guided_denoising.runtime.qwen_image_runner import QwenImageRunner


class DirectCFGToolCallingController:
    MAX_TOOL_CALLS_PER_INSPECTION = 3
    MAX_REPAINT_AREA = 0.55
    REPAINT_DEDUP_IOU = 0.10
    LATE_REPAINT_PROGRESS = 0.45
    EARLY_LOCAL_TOOL_PROGRESS = 0.90

    def __init__(self, runner: "QwenImageRunner", mask_provider: MaskProvider, cfg: RunConfig):
        self.runner = runner
        self.masks = mask_provider
        self.cfg = cfg
        self._embed_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.errors: list[str] = []
        self.no_ops: list[dict] = []
        self._counter = 0
        self._repaint_boxes: list[list[float]] = []

    def _encode_cached(self, text: str) -> tuple[str, torch.Tensor, torch.Tensor]:
        text = text or " "
        if text not in self._embed_cache:
            self._embed_cache[text] = self.runner.encode(text)
        embeds, ids = self._embed_cache[text]
        return f"direct::{abs(hash(text))}", embeds, ids

    def _clamp_strength(self, value: float) -> float:
        return max(self.cfg.strength_min, min(self.cfg.strength_max, float(value)))

    def _repaint_strengths(self, args: CFGRepaintArgs) -> tuple[float, float]:
        """Resolve hidden actuator settings while preserving legacy explicit calls."""
        repaint = (
            self.cfg.local_repaint_default_strength
            if args.repaint_strength is None
            else args.repaint_strength
        )
        cfg = (
            self.cfg.local_repaint_default_cfg_strength
            if args.cfg_strength is None
            else args.cfg_strength
        )
        return self._clamp_strength(repaint), self._clamp_strength(cfg)

    def _repaint_positive_prompt(self, local_positive: str, preserve: str = "", local_only: bool = False) -> str:
        positive = self._join_prompt(local_positive, preserve)
        if local_only:
            return positive
        if self.cfg.local_repaint_backend != "scheduler_restart":
            return positive
        if self.cfg.local_repaint_prompt_mode == "local":
            # The branch sees only the local request. Under "scene" the whole prompt is
            # prepended, and the regrowth follows what the scene implies rather than what
            # the box asked for (a truck box coming back as a penguin).
            return positive
        return (
            f"{self.cfg.prompt}. Local redraw inside the supplied box only: "
            f"{positive}"
        )

    @staticmethod
    def _box_area(mask_spec) -> float | None:
        box = getattr(mask_spec, "box", None)
        if not box or len(box) != 4:
            return None
        return max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))

    @staticmethod
    def _iou(a: list[float], b: list[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    def _clamp_window(self, requested_start: float, requested_end: float, current_progress: float) -> tuple[float, float]:
        start = min(current_progress, requested_start)
        end = max(0.0, min(float(requested_end), start))
        return start, end

    def _token_mask(self, mask_spec, *, repaint: bool = False) -> torch.Tensor:
        provider = self.masks
        if repaint and isinstance(provider, BoxMaskProvider):
            provider = BoxMaskProvider(
                blur=self.cfg.local_repaint_mask_blur,
                dilate=self.cfg.local_repaint_mask_dilate,
            )
        mask = provider.get_token_mask(
            mask_spec,
            self.cfg.token_height,
            self.cfg.token_width,
            self.runner.device,
            self.runner.dtype,
        )
        feather = float(self.cfg.local_repaint_feather_tokens)
        box = getattr(mask_spec, "box", None)
        if repaint and feather > 0 and box is not None:
            # Outward-only ramp: 1 inside the box, linear falloff to 0 over `feather` tokens.
            th, tw = self.cfg.token_height, self.cfg.token_width
            x1, y1, x2, y2 = box[0] * tw, box[1] * th, box[2] * tw, box[3] * th
            rows = torch.arange(th, device=mask.device, dtype=torch.float32) + 0.5
            cols = torch.arange(tw, device=mask.device, dtype=torch.float32) + 0.5
            dy = torch.clamp(torch.maximum(y1 - rows, rows - y2), min=0.0)[:, None]
            dx = torch.clamp(torch.maximum(x1 - cols, cols - x2), min=0.0)[None, :]
            ramp = torch.clamp(1.0 - torch.sqrt(dx * dx + dy * dy) / feather, 0.0, 1.0)
            ramp = ramp.reshape(-1)[None, :, None].to(mask.dtype)
            mask = torch.maximum(mask, ramp)
        return mask

    @staticmethod
    def _join_prompt(main: str, preserve: str) -> str:
        main = (main or "").strip()
        preserve = (preserve or "").strip()
        if preserve:
            return f"{main}. Preserve: {preserve}"
        return main

    def _make_masked_cfg(
        self,
        *,
        positive: str,
        negative: str,
        mask,
        strength: float,
        start: float,
        end: float,
        label: str,
    ):
        pos_key, pos_e, pos_i = self._encode_cached(positive)
        neg_key, neg_e, neg_i = self._encode_cached(negative or " ")
        return MaskedCFGIntervention(
            pos_key=pos_key,
            neg_key=neg_key,
            pos_embeds=pos_e,
            neg_embeds=neg_e,
            pos_ids=pos_i,
            neg_ids=neg_i,
            mask_token=mask,
            strength=strength,
            cfg_scale=self.cfg.guidance_scale,
            timestep_start=start,
            timestep_end=end,
            label=label,
        )

    def compile(self, report: VLMReport, current_progress: float) -> list[Intervention]:
        out: list[Intervention] = []
        tool_calls = (
            report.tool_calls
            if self.cfg.unrestricted_direct_cfg
            else report.tool_calls[: self.MAX_TOOL_CALLS_PER_INSPECTION]
        )
        for tc in tool_calls:
            try:
                args = tc.parsed_args()
            except Exception as e:
                self.errors.append(f"{tc.tool}: invalid args: {e}")
                continue
            try:
                out.extend(self._build(tc.tool, args, current_progress))
            except Exception as e:
                self.errors.append(f"{tc.tool}: build failed: {e}")
        if not self.cfg.unrestricted_direct_cfg and len(report.tool_calls) > self.MAX_TOOL_CALLS_PER_INSPECTION:
            self.errors.append(f"capped tool calls {len(report.tool_calls)} -> {self.MAX_TOOL_CALLS_PER_INSPECTION}")
        return out

    def _build(self, tool: str, args, current_progress: float) -> list[Intervention]:
        self._counter += 1

        if isinstance(args, NoOpArgs):
            self.no_ops.append({"reason": args.reason, "confidence": args.confidence, "progress": current_progress})
            return []

        if (
            not self.cfg.unrestricted_direct_cfg
            and not self.cfg.allow_early_local_tools
            and current_progress > self.EARLY_LOCAL_TOOL_PROGRESS
            and isinstance(
                args, (CFGPushArgs, CFGRepaintArgs, CFGSuppressArgs)
            )
        ):
            self.errors.append(
                f"{tool}: local action rejected at noisy progress={current_progress:.2f}; "
                "wait until progress <= 0.90"
            )
            return []

        start, end = self._clamp_window(args.timestep_start, args.timestep_end, current_progress)
        if (
            self.cfg.local_intervention_span > 0
            and isinstance(args, (CFGPushArgs, CFGRepaintArgs, CFGSuppressArgs))
        ):
            end = max(end, max(0.0, start - self.cfg.local_intervention_span))

        if isinstance(args, CFGPushArgs):
            mask = self._token_mask(args.region)
            positive = self._join_prompt(args.positive, args.preserve)
            return [
                self._make_masked_cfg(
                    positive=positive,
                    negative=args.negative,
                    mask=mask,
                    strength=self._clamp_strength(args.strength),
                    start=start,
                    end=end,
                    label=f"cfg_push#{self._counter}",
                )
            ]

        if isinstance(args, CFGRepaintArgs):
            if not args.positive.strip():
                self.errors.append("cfg_repaint missing positive prompt; skipped")
                return []
            if not self.cfg.unrestricted_direct_cfg and current_progress < self.LATE_REPAINT_PROGRESS:
                self.errors.append(f"late cfg_repaint at progress={current_progress:.2f}; skipped")
                return []
            area = self._box_area(args.region)
            if (
                not self.cfg.unrestricted_direct_cfg
                and not self.cfg.allow_large_repaint
                and area is not None
                and area > self.MAX_REPAINT_AREA
            ):
                self.errors.append(f"cfg_repaint box too large ({area:.2f} > {self.MAX_REPAINT_AREA:.2f}); skipped")
                return []
            box = getattr(args.region, "box", None)
            if (
                box is not None
                and not self.cfg.unrestricted_direct_cfg
                and not self.cfg.allow_repeated_repaint
            ):
                if any(self._iou(box, prev) > self.REPAINT_DEDUP_IOU for prev in self._repaint_boxes):
                    self.errors.append("repeated cfg_repaint on same region; skipped")
                    return []
            if box is not None and not self.cfg.unrestricted_direct_cfg:
                self._repaint_boxes.append(box)
            mask = self._token_mask(args.region, repaint=True)
            local_only = args.local_only
            positive = self._repaint_positive_prompt(args.positive, args.preserve, local_only)
            repaint_strength, cfg_strength = self._repaint_strengths(args)
            guide = self._make_masked_cfg(
                positive=positive,
                negative=args.negative,
                mask=mask,
                strength=cfg_strength,
                start=start,
                end=end,
                label=f"cfg_repaint_guide#{self._counter}",
            )
            trail = guide
            guide_mode = "negative_only" if local_only else self.cfg.local_repaint_guide_mode
            if guide_mode == "negative_only" and args.negative.strip():
                # After the branch, only push away from the negative; the ordinary prompt
                # supplies the detail instead of a short local text.
                trail = self._make_masked_cfg(
                    positive=" ",
                    negative=args.negative,
                    mask=mask,
                    strength=cfg_strength,
                    start=start,
                    end=end,
                    label=f"cfg_repaint_guide_neg#{self._counter}",
                )
            if guide_mode == "away_from_scene":
                # Removal: an emptied box is otherwise refilled by whatever the scene prompt still
                # wants. Inside the mask, pull toward the local text and away from the whole prompt.
                trail = self._make_masked_cfg(
                    positive=positive,
                    negative=f"{self.cfg.prompt}, {args.negative}".strip(", "),
                    mask=mask,
                    strength=cfg_strength,
                    start=start,
                    end=end,
                    label=f"cfg_repaint_guide_scene_neg#{self._counter}",
                )
            if self.cfg.local_repaint_backend == "scheduler_restart":
                if not self.cfg.is_qwen_image:
                    self.errors.append(
                        "scheduler_restart cfg_repaint currently requires model_variant=qwen-image"
                    )
                    return []
                return [
                    SchedulerRepaintIntervention(
                        mask_token=mask,
                        strength=repaint_strength,
                        cfg_strength=cfg_strength,
                        pos=guide.required_conds()[0],
                        neg=guide.required_conds()[1],
                        timestep_start=start,
                        timestep_end=end,
                        label=f"cfg_repaint_restart#{self._counter}",
                    ),
                ] + ([] if guide_mode == "none" else [trail])
            return [
                LocalRepaintIntervention(
                    mask_token=mask,
                    strength=repaint_strength,
                    timestep_start=start,
                    timestep_end=end,
                    label=f"cfg_repaint_noise#{self._counter}",
                ),
                guide,
            ]

        if isinstance(args, CFGSuppressArgs):
            if not args.negative.strip():
                self.errors.append("cfg_suppress missing negative prompt; skipped")
                return []
            mask = self._token_mask(args.region)
            positive = args.preserve.strip() or "clean realistic image region"
            return [
                self._make_masked_cfg(
                    positive=positive,
                    negative=args.negative,
                    mask=mask,
                    strength=self._clamp_strength(args.strength),
                    start=start,
                    end=end,
                    label=f"cfg_suppress#{self._counter}",
                )
            ]

        if isinstance(args, CFGGlobalArgs):
            positive = self._join_prompt(args.positive, args.preserve)
            pos_key, pos_e, pos_i = self._encode_cached(positive)
            neg_key, neg_e, neg_i = self._encode_cached(args.negative or " ")
            return [
                GlobalCFGDeltaIntervention(
                    pos_key=pos_key,
                    neg_key=neg_key,
                    pos_embeds=pos_e,
                    neg_embeds=neg_e,
                    pos_ids=pos_i,
                    neg_ids=neg_i,
                    strength=self._clamp_strength(args.strength),
                    cfg_scale=self.cfg.guidance_scale,
                    timestep_start=start,
                    timestep_end=end,
                    label=f"cfg_global#{self._counter}",
                )
            ]

        self.errors.append(f"{tool}: unsupported by direct CFG controller")
        return []
