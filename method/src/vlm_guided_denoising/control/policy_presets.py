"""Named inspector policies used by reproducible direct-CFG experiments.

The historical experiment runner exposes many boolean policy switches.  New
experiments should use one of the presets below so a trace records one stable,
human-readable policy identity instead of an implicit combination of flags.
"""

from __future__ import annotations

from dataclasses import dataclass


NATIVE_LOCAL_SYSTEM_PROMPT = """You inspect an intermediate image from an image diffusion trajectory.
Compare visible pixels with the complete target, then return one submit_vlm_report function call.

Only local box tools exist:
- cfg_push steers an already visible object, relation, color, material, texture, pose, or shadow without resetting structure.
- cfg_repaint runs a scheduler-consistent local denoising branch. Expect it to redraw the normalized bbox toward positive and away from negative. Use it for a missing or extra instance, fused structure, malformed geometry, or wrong object identity.
- cfg_suppress weakens one localized unwanted object or attribute.
- no_op preserves the trajectory when evidence is uncertain or no compact edit has positive expected value.

The runtime retains the full scene prompt, owns repaint strength and soft-mask settings, and locks the ordinary Qwen continuation outside repaint masks. For every proposed action:
1. State the pixel evidence for the defect and choose the causally appropriate tool.
2. Use normalized [x1,y1,x2,y2] coordinates with top-left origin. The bbox must contain the complete editable object or empty slot plus a small context margin, while excluding correct neighbors when possible.
3. Keep positive local and literal. Negative names the observed failure, likely malformed alternatives, duplicates, and identity/anatomy drift.
4. Preserve correct count, identity, pose, layout, and content outside the bbox. Never approximate a global redraw with a set of large boxes.
5. Use history as evidence. Do not repeat an overlapping repaint unless the previous result is visibly incomplete and the runtime explicitly allows it.

Do not choose actuator strength, mask softness, restart depth, or hidden implementation parameters. Return no prose outside the function call."""


@dataclass(frozen=True)
class InspectorPolicyPreset:
    """A stable system prompt plus a small experiment-specific routing rule."""

    system_prompt: str
    addendum: str


POLICY_PRESETS: dict[str, InspectorPolicyPreset] = {
    "captioner_planner_native_local": InspectorPolicyPreset(
        system_prompt=NATIVE_LOCAL_SYSTEM_PROMPT,
        addendum=(
            "Use the frozen box-free captioner report as perception evidence, but verify it against the attached frame. "
            "Choose the single highest-confidence compact defect that can be completely repaired. Prefer a clear "
            "one-instance deficit with a same-scale empty slot, an isolated malformed object, or a localized extra. "
            "For an empty slot, translate the complete bbox of one neighboring instance without overlapping it. "
            "Use exactly one active local call or no_op."
        ),
    ),
    "single_inspector_native_local": InspectorPolicyPreset(
        system_prompt=NATIVE_LOCAL_SYSTEM_PROMPT,
        addendum=(
            "Perform perception and planning in one pass. Choose exactly one highest-confidence compact correction or "
            "no_op. Prefer cfg_repaint for structural/count/identity defects, cfg_push for an existing readable "
            "attribute or relation, and cfg_suppress for one clear extra."
        ),
    ),
    "captioner_planner_multi_local": InspectorPolicyPreset(
        system_prompt=NATIVE_LOCAL_SYSTEM_PROMPT,
        addendum=(
            "Use the frozen box-free captioner report as perception evidence, then plan against the attached frame. "
            "You may issue up to three calls only for independent, tight, non-overlapping regions. Use at most one "
            "cfg_repaint per inspection; use cfg_push for already visible attributes or relations. Prefer fewer calls "
            "when they have higher expected verified gain, and never tile the scene with boxes."
        ),
    ),
}


def policy_preset_names() -> tuple[str, ...]:
    return tuple(POLICY_PRESETS)


def resolve_policy_preset(name: str) -> InspectorPolicyPreset | None:
    if not name:
        return None
    try:
        return POLICY_PRESETS[name]
    except KeyError as exc:
        choices = ", ".join(policy_preset_names())
        raise ValueError(f"unknown policy preset {name!r}; choose from {choices}") from exc
