"""Qwen-Image runner with an inspectable denoising loop.

This mirrors the upstream QwenImagePipeline denoising loop closely enough to:
- decode intermediate x0 previews,
- call the VLM inspector/controller stack,
- inject scheduled CFG-style tool deltas before scheduler.step,
- run scheduler-restart repaint branches that rejoin the main trajectory.

ConditioningRef.text_ids carries the Qwen prompt attention mask.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Iterator

import numpy as np
import torch
from diffusers import DiffusionPipeline
from PIL import Image

from .config import RunConfig
from .state import StepState
from .scheduler_repaint import (
    flow_match_scale_noise,
    harmonic_fill,
    outside_max_abs_delta,
    reference_lock,
    restart_start_index,
)
from .utils import make_generator, randn_like_on
from vlm_guided_denoising.tools.local_repaint import SchedulerRepaintIntervention

if TYPE_CHECKING:
    from vlm_guided_denoising.control.direct_cfg_controller import DirectCFGToolCallingController
    from vlm_guided_denoising.control.vlm_inspector import VLMInspector
    from vlm_guided_denoising.tools.base import Intervention


def _qwen_calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def _retrieve_timesteps(scheduler, num_inference_steps, device, sigmas, **kwargs):
    scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
    return scheduler.timesteps, len(scheduler.timesteps)


def _pad_qwen_prompt_batch(
    conds: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    keys: list[str],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    embeds = [conds[k][0] for k in keys]
    masks = [conds[k][1] for k in keys]
    max_len = max(e.shape[1] for e in embeds)
    padded_embeds = []
    padded_masks = []
    needs_mask = any(m is not None for m in masks) or any(e.shape[1] != max_len for e in embeds)
    for embed, mask in zip(embeds, masks):
        pad = max_len - embed.shape[1]
        if pad:
            embed_pad = torch.zeros(embed.shape[0], pad, embed.shape[2], dtype=embed.dtype, device=embed.device)
            embed = torch.cat([embed, embed_pad], dim=1)
        padded_embeds.append(embed)
        if needs_mask:
            if mask is None:
                mask = torch.ones(embed.shape[0], max_len - pad, dtype=torch.long, device=embed.device)
            if pad:
                mask_pad = torch.zeros(mask.shape[0], pad, dtype=mask.dtype, device=mask.device)
                mask = torch.cat([mask, mask_pad], dim=1)
            padded_masks.append(mask)
    enc_mask = torch.cat(padded_masks, dim=0) if needs_mask else None
    return torch.cat(padded_embeds, dim=0), enc_mask


class QwenImageRunner:
    MAX_ACTIVE_INTERVENTIONS = 4

    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.pipe = None
        self.device = cfg.torch_device
        self.dtype = cfg.torch_dtype

    def load(self) -> None:
        try:
            self.pipe = DiffusionPipeline.from_pretrained(self.cfg.repo_id, torch_dtype=self.dtype)
        except TypeError:
            # Newer Diffusers docs also accept dtype=...
            self.pipe = DiffusionPipeline.from_pretrained(self.cfg.repo_id, dtype=self.dtype)
        if self.cfg.enable_cpu_offload and self.device.type == "cuda":
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def encode(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        embeds, mask = self.pipe.encode_prompt(
            prompt=prompt if prompt else " ",
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=512,
        )
        return embeds.to(self.dtype), mask

    @torch.no_grad()
    def _predict_batch(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        conds: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
        img_shapes,
        guidance: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        keys = list(conds)
        b = len(keys)
        hidden = torch.cat([latents] * b, dim=0).to(self.pipe.transformer.dtype)
        enc, enc_mask = _pad_qwen_prompt_batch(conds, keys)
        enc = enc.to(self.pipe.transformer.dtype)
        timestep = t.expand(b).to(hidden.dtype)
        if guidance is not None:
            guidance = guidance[:1].expand(b)

        out = self.pipe.transformer(
            hidden_states=hidden,
            timestep=timestep / 1000,
            guidance=guidance,
            encoder_hidden_states_mask=enc_mask,
            encoder_hidden_states=enc,
            img_shapes=img_shapes * b,
            attention_kwargs=getattr(self.pipe, "_attention_kwargs", {}) or {},
            return_dict=False,
        )[0]
        return {key: out[idx : idx + 1].to(latents.dtype) for idx, key in enumerate(keys)}

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor, height: int | None = None, width: int | None = None) -> "Image.Image":
        height = height or self.cfg.image_height
        width = width or self.cfg.image_width
        x = self.pipe._unpack_latents(latents, height, width, self.pipe.vae_scale_factor)
        x = x.to(self.pipe.vae.dtype)
        mean = torch.tensor(self.pipe.vae.config.latents_mean).view(1, self.pipe.vae.config.z_dim, 1, 1, 1).to(
            x.device, x.dtype
        )
        std = 1.0 / torch.tensor(self.pipe.vae.config.latents_std).view(1, self.pipe.vae.config.z_dim, 1, 1, 1).to(
            x.device, x.dtype
        )
        x = x / std + mean
        image = self.pipe.vae.decode(x, return_dict=False)[0][:, :, 0]
        image = self.pipe.image_processor.postprocess(image, output_type="pil")
        return image[0]

    def repaint_delta_image(self, delta: torch.Tensor, height: int, width: int) -> "Image.Image":
        """Render per-token latent change as a robust red/yellow heatmap."""
        magnitude = torch.linalg.vector_norm(delta.float(), dim=-1)[0]
        grid = magnitude.reshape(self.cfg.token_height, self.cfg.token_width)
        nonzero = grid[grid > 0]
        scale = torch.quantile(nonzero, 0.95) if nonzero.numel() else torch.tensor(1.0, device=grid.device)
        normalized = (grid / (scale + 1e-8)).clamp(0, 1).cpu().numpy()
        rgb = np.zeros((*normalized.shape, 3), dtype=np.uint8)
        rgb[..., 0] = (255 * normalized).astype(np.uint8)
        rgb[..., 1] = (170 * normalized).astype(np.uint8)
        return Image.fromarray(rgb).resize((width, height), Image.Resampling.NEAREST)

    @torch.no_grad()
    def _run_scheduler_repaint(
        self,
        *,
        source_x0: torch.Tensor,
        main_latents: torch.Tensor,
        intervention: SchedulerRepaintIntervention,
        main_sched_sigmas: torch.Tensor,
        target_index: int,
        generator: torch.Generator,
        img_shapes,
        guidance: torch.Tensor | None,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, Image.Image, list[dict], dict]:
        """Run a masked local branch from an earlier sigma back to the main trajectory."""
        cfg = self.cfg
        start_index = restart_start_index(
            target_index,
            intervention.strength,
            cfg.local_repaint_restart_steps,
            cfg.local_repaint_min_restart_steps,
        )
        branch_sigmas = main_sched_sigmas[start_index : target_index + 1].clone()
        if len(branch_sigmas) < 2:
            raise ValueError("scheduler repaint needs at least one sigma interval")

        scheduler = self.pipe.scheduler.__class__.from_config(self.pipe.scheduler.config)
        # ``set_timesteps(sigmas=...)`` applies dynamic shifting a second time and
        # also treats the slice as a complete schedule ending near zero. Reuse the
        # already shifted main sigmas verbatim so this branch rejoins at exactly the
        # main trajectory's target sigma instead.
        scheduler.sigmas = branch_sigmas.to(device=self.device, dtype=torch.float32)
        scheduler.timesteps = (
            scheduler.sigmas[:-1] * scheduler.config.num_train_timesteps
        )
        scheduler.num_inference_steps = len(scheduler.timesteps)
        scheduler.set_begin_index(0)
        sub_timesteps = scheduler.timesteps
        sub_sigmas = scheduler.sigmas
        mask = intervention.mask_token.to(device=source_x0.device, dtype=source_x0.dtype)
        if cfg.local_repaint_source_fill == "harmonic":
            # only the masked tokens change, so the outside reference below is the same
            source_x0 = harmonic_fill(source_x0, mask, cfg.token_height, cfg.token_width)
        noise = randn_like_on(source_x0, generator)
        branch = flow_match_scale_noise(source_x0, noise, sub_sigmas[0])
        true_cfg_scale = max(1.0, cfg.guidance_scale * intervention.cfg_strength)
        frames: list[dict] = []
        final_clean = source_x0

        for substep, timestep in enumerate(sub_timesteps):
            conds = {
                intervention.pos.key: (intervention.pos.embeds, intervention.pos.text_ids),
                intervention.neg.key: (intervention.neg.embeds, intervention.neg.text_ids),
            }
            predictions = self._predict_batch(branch, timestep, conds, img_shapes, guidance)
            positive = predictions[intervention.pos.key]
            negative = predictions[intervention.neg.key]
            local_velocity = negative + true_cfg_scale * (positive - negative)
            cond_norm = torch.norm(positive, dim=-1, keepdim=True)
            velocity_norm = torch.norm(local_velocity, dim=-1, keepdim=True)
            local_velocity = local_velocity * (cond_norm / (velocity_norm + 1e-8))

            sigma = sub_sigmas[substep].to(branch.device, branch.dtype)
            local_x0 = branch - sigma * local_velocity
            final_clean = reference_lock(local_x0, source_x0, mask)
            capture_stride = cfg.local_repaint_capture_stride
            if capture_stride and (
                substep % capture_stride == 0 or substep == len(sub_timesteps) - 1
            ):
                frames.append(
                    {
                        "substep": substep,
                        "sigma": float(sigma),
                        "image": self.decode_latents(final_clean, height, width),
                    }
                )

            branch = scheduler.step(
                local_velocity, timestep, branch, return_dict=False
            )[0]
            next_sigma = sub_sigmas[substep + 1].to(branch.device, branch.dtype)
            reference_next = flow_match_scale_noise(source_x0, noise, next_sigma)
            branch = reference_lock(branch, reference_next, mask)

        result = reference_lock(branch, main_latents, mask)
        metrics = {
            "backend": "scheduler_restart",
            "start_index": start_index,
            "target_index": target_index,
            "restart_sigma": round(float(sub_sigmas[0]), 6),
            "target_sigma": round(float(sub_sigmas[len(sub_timesteps)]), 6),
            "substeps": len(sub_timesteps),
            "true_cfg_scale": round(float(true_cfg_scale), 4),
            "mask_mean": round(float(mask.float().mean()), 6),
            "outside_mask_max_abs_latent_delta": outside_max_abs_delta(
                result, main_latents, mask
            ),
        }
        return result, self.decode_latents(final_clean, height, width), frames, metrics

    def _scheduler_for_main_continuation(
        self,
        *,
        sched_sigmas: torch.Tensor,
        timesteps: torch.Tensor,
        begin_index: int,
    ):
        """Clone the main schedule for an exact unedited reference continuation."""
        scheduler = self.pipe.scheduler.__class__.from_config(self.pipe.scheduler.config)
        scheduler.sigmas = sched_sigmas.clone().to(device=self.device, dtype=torch.float32)
        scheduler.timesteps = timesteps.clone().to(device=self.device)
        scheduler.num_inference_steps = len(timesteps)
        scheduler.set_begin_index(begin_index)
        return scheduler

    @torch.no_grad()
    def generate(
        self,
        *,
        inspector: "VLMInspector | None" = None,
        controller: "DirectCFGToolCallingController | None" = None,
        apply_corrections: bool = True,
        preview_every_step: bool = False,
    ) -> Iterator[StepState]:
        assert self.pipe is not None, "call load() first"
        cfg = self.cfg
        device = self.device
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        transformer_forward_batches = 0
        conditioning_evaluations = 0
        additional_conditioning_evaluations = 0
        preview_decodes = 0
        vlm_calls = 0
        vlm_latency_s = 0.0
        vlm_input_tokens = 0
        vlm_output_tokens = 0
        vlm_total_tokens = 0
        kie_credits_consumed = 0.0
        tool_calls = 0
        active_tool_calls = 0
        scheduler_repaint_calls = 0
        scheduler_repaint_steps = 0
        scheduler_repaint_lock_steps = 0
        height = cfg.image_height
        width = cfg.image_width
        generator = make_generator(device, cfg.seed)

        prompt_embeds, prompt_mask = self.encode(cfg.prompt)
        # Qwen Image enables true CFG only when a negative prompt is present.
        do_cfg = cfg.guidance_scale > 1
        neg_embeds, neg_mask = self.encode(" ") if do_cfg else (None, None)

        num_channels_latents = self.pipe.transformer.config.in_channels // 4
        latents = self.pipe.prepare_latents(
            1, num_channels_latents, height, width, prompt_embeds.dtype, device, generator
        )
        img_shapes = [[(1, height // self.pipe.vae_scale_factor // 2, width // self.pipe.vae_scale_factor // 2)]]

        sigmas = np.linspace(1.0, 1 / cfg.num_steps, cfg.num_steps)
        progresses = np.linspace(1.0, 0.0, cfg.num_steps).tolist()
        image_seq_len = latents.shape[1]
        mu = _qwen_calculate_shift(
            image_seq_len,
            self.pipe.scheduler.config.get("base_image_seq_len", 256),
            self.pipe.scheduler.config.get("max_image_seq_len", 4096),
            self.pipe.scheduler.config.get("base_shift", 0.5),
            self.pipe.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, _ = _retrieve_timesteps(self.pipe.scheduler, cfg.num_steps, device, sigmas=sigmas, mu=mu)
        self.pipe.scheduler.set_begin_index(0)
        sched_sigmas = self.pipe.scheduler.sigmas

        if self.pipe.transformer.config.guidance_embeds:
            guidance = torch.full([1], cfg.guidance_scale, device=device, dtype=torch.float32)
        else:
            guidance = None
        self.pipe._attention_kwargs = {}

        n = len(timesteps)
        if len(progresses) != n:
            progresses = [1.0 - (i / (n - 1) if n > 1 else 0.0) for i in range(n)]
        inspection_idx = self._inspection_step_indices(progresses, cfg.inspection_points)
        inspection_steps = sorted(inspection_idx)
        inspection_ordinal = {step: ordinal for ordinal, step in enumerate(inspection_steps, start=1)}
        inspection_schedule = [round(progresses[step], 4) for step in inspection_steps]
        active: list["Intervention"] = []
        repaint_reference_latents: torch.Tensor | None = None
        repaint_reference_scheduler = None
        repaint_lock_mask: torch.Tensor | None = None
        recent_tool_calls: list[dict] = []
        recent_findings: list[str] = []

        for i, t in enumerate(timesteps):
            progress = progresses[i]
            sigma_i = float(sched_sigmas[i])
            conds = {"__pos__": (prompt_embeds, prompt_mask)}
            if do_cfg:
                conds["__neg__"] = (neg_embeds, neg_mask)
            tools_enabled = progress > cfg.tool_cutoff_progress
            step_active = [iv for iv in active if iv.is_active(progress)] if tools_enabled else []
            for iv in step_active:
                for c in iv.required_conds():
                    conds.setdefault(c.key, (c.embeds, c.text_ids))

            base_condition_count = 2 if do_cfg else 1
            reference_next = None
            if repaint_reference_latents is not None:
                reference_conds = {"__pos__": (prompt_embeds, prompt_mask)}
                if do_cfg:
                    reference_conds["__neg__"] = (neg_embeds, neg_mask)
                reference_predictions = self._predict_batch(
                    repaint_reference_latents,
                    t,
                    reference_conds,
                    img_shapes,
                    guidance,
                )
                reference_pos = reference_predictions["__pos__"]
                if do_cfg:
                    reference_neg = reference_predictions["__neg__"]
                    reference_eps = reference_neg + cfg.guidance_scale * (
                        reference_pos - reference_neg
                    )
                    reference_cond_norm = torch.norm(
                        reference_pos, dim=-1, keepdim=True
                    )
                    reference_eps_norm = torch.norm(
                        reference_eps, dim=-1, keepdim=True
                    )
                    reference_eps = reference_eps * (
                        reference_cond_norm / (reference_eps_norm + 1e-8)
                    )
                else:
                    reference_eps = reference_pos
                reference_next = repaint_reference_scheduler.step(
                    reference_eps,
                    t,
                    repaint_reference_latents,
                    return_dict=False,
                )[0]
                transformer_forward_batches += 1
                conditioning_evaluations += base_condition_count
                additional_conditioning_evaluations += base_condition_count
                scheduler_repaint_lock_steps += 1

            transformer_forward_batches += 1
            conditioning_evaluations += len(conds)
            additional_conditioning_evaluations += max(0, len(conds) - base_condition_count)
            noise_by_key = self._predict_batch(latents, t, conds, img_shapes, guidance)
            eps_pos = noise_by_key["__pos__"]
            if do_cfg:
                eps_neg = noise_by_key["__neg__"]
                eps_base = eps_neg + cfg.guidance_scale * (eps_pos - eps_neg)
                cond_norm = torch.norm(eps_pos, dim=-1, keepdim=True)
                noise_norm = torch.norm(eps_base, dim=-1, keepdim=True)
                eps_base = eps_base * (cond_norm / noise_norm)
            else:
                eps_base = eps_pos

            tool_delta = torch.zeros_like(eps_base)
            for iv in step_active:
                tool_delta = tool_delta + iv.delta(noise_by_key)
            if cfg.tool_delta_max_ratio > 0 and step_active:
                base_norm = torch.norm(eps_base.float(), dim=-1, keepdim=True)
                delta_norm = torch.norm(tool_delta.float(), dim=-1, keepdim=True)
                max_delta_norm = cfg.tool_delta_max_ratio * base_norm
                scale = torch.clamp(max_delta_norm / (delta_norm + 1e-6), max=1.0)
                tool_delta = tool_delta * scale.to(tool_delta.dtype)
            eps = eps_base + tool_delta

            # The preview must include the active tool direction. Using eps_base here
            # made local CFG calls invisible in traces even though they changed the
            # scheduler trajectory.
            x0_est = latents - sigma_i * eps
            latents_dtype = latents.dtype
            latents = self.pipe.scheduler.step(eps, t, latents, return_dict=False)[0]
            if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                latents = latents.to(latents_dtype)

            steps_remaining = len(timesteps) - 1 - i
            repaint_fires_now = any(
                iv.label.startswith("cfg_repaint_noise#") and not getattr(iv, "_fired", True)
                for iv in step_active
            )
            before_post_step = latents
            for iv in step_active:
                latents = iv.post_step(latents, sigma_i, progress, steps_remaining, generator)
            if reference_next is not None:
                repaint_reference_latents = reference_next
                latents = reference_lock(latents, reference_next, repaint_lock_mask)

            is_inspect = i in inspection_idx
            state = StepState(
                step=i,
                total_steps=len(timesteps),
                progress=progress,
                sigma=sigma_i,
                is_inspection=is_inspect,
                active_interventions=[iv.describe() for iv in step_active],
                elapsed_s=time.time() - t0,
            )
            if repaint_fires_now and preview_every_step:
                # This deliberately decodes the current noisy latent rather than an
                # x0 estimate, exposing the actual one-shot repaint reset in traces.
                state.post_repaint_preview = self.decode_latents(latents, height, width)
                state.repaint_delta_preview = self.repaint_delta_image(latents - before_post_step, height, width)
                preview_decodes += 1

            should_decode_step = preview_every_step and (i % cfg.preview_stride == 0 or i == n - 1)
            needs_inspection_preview = is_inspect and inspector is not None and apply_corrections
            if needs_inspection_preview or should_decode_step:
                preview = self.decode_latents(x0_est, height, width)
                preview_decodes += 1
                state.preview = preview
                if needs_inspection_preview:
                    ordinal = inspection_ordinal[i]
                    history = {
                        "active_interventions": [iv.label for iv in step_active],
                        "recent_tool_calls": recent_tool_calls[-8:],
                        "recent_findings": recent_findings[-4:],
                        "inspection_index": ordinal,
                        "inspection_total": len(inspection_steps),
                        "inspection_schedule": inspection_schedule,
                        "remaining_inspection_points": inspection_schedule[ordinal:],
                        "is_last_inspection": ordinal == len(inspection_steps),
                    }
                    inspection_started = time.perf_counter()
                    report = inspector.inspect(
                        prompt=cfg.prompt,
                        image=preview,
                        progress=progress,
                        history=history,
                    )
                    vlm_calls += 1
                    vlm_latency_s += time.perf_counter() - inspection_started
                    usage = dict(getattr(inspector, "last_usage", {}) or {})
                    credits = float(getattr(inspector, "last_credits_consumed", 0.0) or 0.0)
                    caption_usage = dict(getattr(inspector, "last_caption_usage", {}) or {})
                    planner_usage = dict(getattr(inspector, "last_planner_usage", {}) or {})
                    if caption_usage:
                        usage["captioner"] = caption_usage
                        usage["captioner_credits"] = float(
                            getattr(inspector, "last_caption_credits", 0.0) or 0.0
                        )
                    if planner_usage:
                        usage["planner"] = planner_usage
                        usage["planner_credits"] = float(
                            getattr(inspector, "last_planner_credits", 0.0) or 0.0
                        )
                    state.vlm_usage = usage
                    state.vlm_credits_consumed = credits
                    vlm_input_tokens += int(usage.get("input_tokens", 0) or 0)
                    vlm_output_tokens += int(usage.get("output_tokens", 0) or 0)
                    vlm_total_tokens += int(usage.get("total_tokens", 0) or 0)
                    kie_credits_consumed += credits
                    tool_calls += len(report.tool_calls)
                    active_tool_calls += sum(tc.tool != "no_op" for tc in report.tool_calls)
                    state.report = report
                    recent_findings.append(str(report.analysis or ""))
                    for tc in report.tool_calls:
                        args = tc.arguments
                        region = args.get("region") or args.get("mask") or {}
                        recent_tool_calls.append(
                            {
                                "tool": tc.tool,
                                "object_name": args.get("object_name") or args.get("positive") or args.get("reason", ""),
                                "region_box": region.get("box") if isinstance(region, dict) else None,
                                "positive": args.get("positive") or args.get("positive_prompt") or "",
                                "negative": args.get("negative") or args.get("negative_prompt") or "",
                                "progress": round(progress, 2),
                            }
                        )
                    if controller is not None:
                        new_ivs = controller.compile(report, current_progress=progress)
                        restart_ivs = [
                            iv for iv in new_ivs if isinstance(iv, SchedulerRepaintIntervention)
                        ]
                        active.extend(
                            iv for iv in new_ivs if not isinstance(iv, SchedulerRepaintIntervention)
                        )
                        if not cfg.unrestricted_direct_cfg and len(active) > self.MAX_ACTIVE_INTERVENTIONS:
                            active = active[-self.MAX_ACTIVE_INTERVENTIONS :]
                        state.new_interventions = [iv.describe() for iv in new_ivs]
                        repaint_records = []
                        for restart_iv in restart_ivs:
                            if i + 1 >= len(timesteps):
                                controller.errors.append(
                                    "scheduler_restart cfg_repaint requested after final sigma interval"
                                )
                                continue
                            before_restart = latents
                            (
                                latents,
                                restart_preview,
                                restart_frames,
                                restart_metrics,
                            ) = self._run_scheduler_repaint(
                                source_x0=x0_est,
                                main_latents=latents,
                                intervention=restart_iv,
                                main_sched_sigmas=sched_sigmas,
                                target_index=i + 1,
                                generator=generator,
                                img_shapes=img_shapes,
                                guidance=guidance,
                                height=height,
                                width=width,
                            )
                            scheduler_repaint_calls += 1
                            scheduler_repaint_steps += int(restart_metrics["substeps"])
                            transformer_forward_batches += int(restart_metrics["substeps"])
                            conditioning_evaluations += 2 * int(restart_metrics["substeps"])
                            additional_conditioning_evaluations += 2 * int(
                                restart_metrics["substeps"]
                            )
                            state.post_repaint_preview = restart_preview
                            state.repaint_delta_preview = self.repaint_delta_image(
                                latents - before_restart, height, width
                            )
                            state.repaint_subtrajectory_previews.extend(restart_frames)
                            repaint_records.append(restart_metrics)
                            if cfg.local_repaint_lock_outside:
                                if repaint_reference_latents is None:
                                    repaint_reference_latents = before_restart.clone()
                                    repaint_reference_scheduler = self._scheduler_for_main_continuation(
                                        sched_sigmas=sched_sigmas,
                                        timesteps=timesteps,
                                        begin_index=i + 1,
                                    )
                                restart_mask = restart_iv.mask_token.to(
                                    device=latents.device, dtype=latents.dtype
                                )
                                repaint_lock_mask = (
                                    restart_mask
                                    if repaint_lock_mask is None
                                    else 1 - (1 - repaint_lock_mask) * (1 - restart_mask)
                                )
                        if repaint_records:
                            state.repaint_metrics = {"calls": repaint_records}
            yield state

        final = self.decode_latents(latents, height, width)
        preview_decodes += 1
        runtime_metrics = {
            "diffusion_steps": len(timesteps),
            "transformer_forward_batches": transformer_forward_batches,
            "conditioning_evaluations": conditioning_evaluations,
            "additional_conditioning_evaluations": additional_conditioning_evaluations,
            "preview_decodes": preview_decodes,
            "vlm_calls": vlm_calls,
            "vlm_latency_s": round(vlm_latency_s, 4),
            "vlm_input_tokens": vlm_input_tokens,
            "vlm_output_tokens": vlm_output_tokens,
            "vlm_total_tokens": vlm_total_tokens,
            "kie_credits_consumed": round(kie_credits_consumed, 6),
            "tool_calls": tool_calls,
            "active_tool_calls": active_tool_calls,
            "scheduler_repaint_calls": scheduler_repaint_calls,
            "scheduler_repaint_steps": scheduler_repaint_steps,
            "scheduler_repaint_lock_steps": scheduler_repaint_lock_steps,
        }
        if device.type == "cuda":
            runtime_metrics.update(
                {
                    "cuda_peak_allocated_mb": round(
                        torch.cuda.max_memory_allocated(device) / (1024**2), 2
                    ),
                    "cuda_peak_reserved_mb": round(
                        torch.cuda.max_memory_reserved(device) / (1024**2), 2
                    ),
                }
            )
        yield StepState(
            step=len(timesteps),
            total_steps=len(timesteps),
            progress=0.0,
            sigma=0.0,
            final=final,
            elapsed_s=time.time() - t0,
            runtime_metrics=runtime_metrics,
        )

    @staticmethod
    def _inspection_step_indices(progresses: list[float], points: tuple[float, ...]) -> set[int]:
        idx = set()
        for p in points:
            nearest = min(range(len(progresses)), key=lambda i: abs(progresses[i] - p))
            idx.add(nearest)
        return idx
