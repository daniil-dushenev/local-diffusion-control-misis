"""Run one paired Qwen-Image experiment using the local-only inspector policy."""
import argparse
import json
from pathlib import Path

import torch

from .control.direct_cfg_controller import DirectCFGToolCallingController
from .control.kie_gpt_inspector import KIEGPTVLMInspector
from .control.masks import BoxMaskProvider
from .control.policy_presets import resolve_policy_preset
from .runtime.config import RunConfig
from .runtime.qwen_image_runner import QwenImageRunner


def experiment_config(prompt: str, seed: int, output: Path, device: str = "cuda") -> RunConfig:
    name = "single_inspector_native_local"
    policy = resolve_policy_preset(name)
    return RunConfig(
        prompt=prompt, seed=seed, output_dir=str(output), device=device,
        model_variant="qwen-image", resolution=512, num_steps=50, guidance_scale=4.0,
        inspection_points=(0.86, 0.68, 0.50, 0.32),
        vlm_model="gpt-6-astra", vlm_reasoning_effort="high", vlm_preview_size=768,
        vlm_policy_preset=name, vlm_system_prompt_override=policy.system_prompt,
        vlm_system_prompt_addendum=policy.addendum, vlm_local_tools_only=True,
        local_repaint_backend="scheduler_restart", local_repaint_capture_stride=2,
        local_intervention_span=0.18, local_repaint_min_progress=0.45,
        local_max_tool_calls=1, strength_max=1.35, tool_cutoff_progress=0.30,
        preview_stride=2,
    )


def run_pair(runner, inspector, output: Path) -> None:
    cfg = runner.cfg
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(cfg.to_json(), indent=2), encoding="utf-8")
    controller = DirectCFGToolCallingController(
        runner, BoxMaskProvider(blur=cfg.mask_blur, dilate=cfg.mask_dilate), cfg
    )
    for arm, corrected in [("baseline", False), ("corrected", True)]:
        inspections = []
        # generate() constructs a fresh RNG from the same seed for each arm.
        for state in runner.generate(
            inspector=inspector if corrected else None,
            controller=controller if corrected else None,
            apply_corrections=corrected,
            preview_every_step=True,
        ):
            if corrected and state.is_inspection:
                if not state.report or len(state.report.tool_calls) != 1:
                    raise RuntimeError(f"No valid single decision at step {state.step}; not a no-op.")
                state.preview.save(output / f"preview_{state.step:02d}.png")
                inspections.append({
                    "step": state.step, "progress": state.progress,
                    "call": state.report.tool_calls[0].model_dump(),
                    "applied": state.new_interventions, "repaint": state.repaint_metrics,
                })
            if state.final is not None:
                if corrected and len(inspections) != len(cfg.inspection_points):
                    raise RuntimeError("Incomplete inspection schedule")
                state.final.save(output / f"{arm}.png")
                record = {
                    "seconds": state.elapsed_s, "metrics": state.runtime_metrics,
                    "inspections": inspections, "controller_errors": controller.errors,
                }
                (output / f"{arm}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                break
        else:
            raise RuntimeError(f"No final image for {arm}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--live", action="store_true",
                        help="Send prompt and previews to the paid KIE inspector.")
    args = parser.parse_args()
    if not args.live:
        parser.error("Use --live to explicitly enable remote inspection.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if not torch.cuda.is_available():
        parser.error("The full paired run requires a CUDA GPU.")
    cfg = experiment_config(args.prompt, args.seed, args.output)
    inspector = KIEGPTVLMInspector(
        model=cfg.vlm_model, preview_size=cfg.vlm_preview_size,
        reasoning_effort=cfg.vlm_reasoning_effort,
        system_prompt_addendum=cfg.vlm_system_prompt_addendum,
        system_prompt_override=cfg.vlm_system_prompt_override,
        local_tools_only=cfg.vlm_local_tools_only,
        local_repaint_min_progress=cfg.local_repaint_min_progress,
        local_max_tool_calls=cfg.local_max_tool_calls,
        allow_repeated_repaint=cfg.allow_repeated_repaint,
    )
    runner = QwenImageRunner(cfg)
    runner.load()
    run_pair(runner, inspector, args.output)


if __name__ == "__main__":
    main()
