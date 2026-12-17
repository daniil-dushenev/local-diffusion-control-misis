import torch
from types import SimpleNamespace

from vlm_guided_denoising.control.direct_cfg_controller import DirectCFGToolCallingController
from vlm_guided_denoising.control.masks import BoxMaskProvider
from vlm_guided_denoising.control.schemas import CFGRepaintArgs
from vlm_guided_denoising.control.vlm_inspector import (
    DIRECT_CFG_REPORT_JSON_SCHEMA,
    VLMInspector,
)
from vlm_guided_denoising.runtime.config import RunConfig
from vlm_guided_denoising.runtime.scheduler_repaint import (
    flow_match_scale_noise,
    outside_max_abs_delta,
    reference_lock,
    restart_start_index,
)


def test_restart_strength_maps_to_bounded_earlier_index() -> None:
    assert restart_start_index(20, 0.75, 16, 8) == 8
    assert restart_start_index(20, 0.10, 16, 8) == 12
    assert restart_start_index(5, 1.00, 16, 8) == 0


def test_flow_match_scale_noise_endpoints_and_midpoint() -> None:
    clean = torch.tensor([[[1.0, 3.0]]])
    noise = torch.tensor([[[5.0, 7.0]]])

    torch.testing.assert_close(flow_match_scale_noise(clean, noise, 0.0), clean)
    torch.testing.assert_close(flow_match_scale_noise(clean, noise, 1.0), noise)
    torch.testing.assert_close(
        flow_match_scale_noise(clean, noise, 0.5),
        torch.tensor([[[3.0, 5.0]]]),
    )


def test_reference_lock_preserves_zero_mask_exactly() -> None:
    local = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])
    reference = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    mask = torch.tensor([[[0.0, 0.5], [1.0, 0.0]]])

    result = reference_lock(local, reference, mask)

    torch.testing.assert_close(
        result,
        torch.tensor([[[1.0, 11.0], [30.0, 4.0]]]),
    )
    assert outside_max_abs_delta(result, reference, mask) == 0.0


def test_reference_lock_reports_outside_drift() -> None:
    reference = torch.zeros(1, 2, 2)
    candidate = reference.clone()
    candidate[0, 0, 0] = 0.25
    mask = torch.tensor([[[0.0, 1.0], [1.0, 1.0]]])

    assert outside_max_abs_delta(candidate, reference, mask) == 0.25


def compact_repaint_args(**overrides) -> CFGRepaintArgs:
    values = {
        "region": {"type": "box", "box": [0.2, 0.1, 0.4, 0.5]},
        "positive": "one complete red violin",
        "negative": "blank wall, cropped violin",
        "timestep_start": 0.82,
        "timestep_end": 0.63,
    }
    values.update(overrides)
    return CFGRepaintArgs.model_validate(values)


def test_live_repaint_schema_exposes_only_semantic_and_spatial_inputs() -> None:
    branches = DIRECT_CFG_REPORT_JSON_SCHEMA["schema"]["properties"]["tool_calls"]["items"]["anyOf"]
    repaint = next(
        branch for branch in branches
        if branch["properties"]["tool"]["enum"] == ["cfg_repaint"]
    )
    arguments = repaint["properties"]["arguments"]

    assert set(arguments["properties"]) == {
        "bbox",
        "positive",
        "negative",
        "timestep_start",
        "timestep_end",
    }
    assert set(arguments["required"]) == set(arguments["properties"])


def test_direct_cfg_schema_does_not_expose_insert() -> None:
    branches = DIRECT_CFG_REPORT_JSON_SCHEMA["schema"]["properties"]["tool_calls"]["items"]["anyOf"]
    tools = {branch["properties"]["tool"]["enum"][0] for branch in branches}

    assert "cfg_insert" not in tools


def test_compact_repaint_uses_runtime_strength_defaults() -> None:
    cfg = RunConfig(
        model_variant="qwen-image",
        local_repaint_default_strength=0.91,
        local_repaint_default_cfg_strength=1.07,
    )
    controller = DirectCFGToolCallingController(runner=None, mask_provider=None, cfg=cfg)

    assert controller._repaint_strengths(compact_repaint_args()) == (0.91, 1.07)


def test_scheduler_repaint_locks_outside_by_default() -> None:
    cfg = RunConfig(model_variant="qwen-image", local_repaint_backend="scheduler_restart")

    assert cfg.local_repaint_lock_outside is True
    assert cfg.local_repaint_mask_blur == 0.35
    assert cfg.local_repaint_mask_dilate == 0


def test_repaint_uses_dedicated_hidden_mask_defaults() -> None:
    cfg = RunConfig(model_variant="qwen-image")
    controller = DirectCFGToolCallingController(
        runner=SimpleNamespace(device=cfg.torch_device, dtype=cfg.torch_dtype),
        mask_provider=BoxMaskProvider(blur=1.5, dilate=1),
        cfg=cfg,
    )
    region = compact_repaint_args().region

    repaint_mask = controller._token_mask(region, repaint=True)
    generic_mask = controller._token_mask(region)

    assert not torch.equal(repaint_mask, generic_mask)


def test_scheduler_repaint_adds_global_scene_context_to_local_positive() -> None:
    cfg = RunConfig(
        model_variant="qwen-image",
        prompt="seven violins above five striped chairs",
        local_repaint_backend="scheduler_restart",
    )
    controller = DirectCFGToolCallingController(runner=None, mask_provider=None, cfg=cfg)

    contextual = controller._repaint_positive_prompt("one small complete violin")

    assert contextual == (
        "seven violins above five striped chairs. Local redraw inside the supplied box only: "
        "one small complete violin"
    )


def test_compact_bbox_call_normalizes_to_internal_region() -> None:
    call = {
        "tool": "cfg_repaint",
        "arguments": {
            "bbox": [0.2, 0.1, 0.4, 0.5],
            "positive": "one complete red violin",
            "negative": "blank wall",
            "timestep_start": 0.82,
            "timestep_end": 0.63,
        },
    }

    normalized = VLMInspector._normalize_direct_cfg_tool_call(call, progress=0.82)
    assert normalized is not None
    args = CFGRepaintArgs.model_validate(normalized["arguments"])
    assert args.region.box == [0.2, 0.1, 0.4, 0.5]
    assert args.repaint_strength is None
    assert args.cfg_strength is None


def test_legacy_repaint_strengths_remain_replayable() -> None:
    cfg = RunConfig(model_variant="qwen-image")
    controller = DirectCFGToolCallingController(runner=None, mask_provider=None, cfg=cfg)

    args = compact_repaint_args(repaint_strength=0.73, cfg_strength=0.84)
    assert controller._repaint_strengths(args) == (0.73, 0.84)
