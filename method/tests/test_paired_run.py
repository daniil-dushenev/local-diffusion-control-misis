"""Offline: use the actual controller, scheduler and sampling loop without model weights."""
import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image

from vlm_guided_denoising.__main__ import experiment_config, run_pair
from vlm_guided_denoising.control.schemas import ToolCall, VLMReport
from vlm_guided_denoising.runtime.qwen_image_runner import QwenImageRunner


class TensorRunner(QwenImageRunner):
    def load(self):
        self.pipe = SimpleNamespace(
            vae_scale_factor=8,
            scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
            transformer=SimpleNamespace(config=SimpleNamespace(in_channels=16, guidance_embeds=False)),
            prepare_latents=lambda batch, channels, height, width, dtype, device, generator:
                torch.randn(batch, (height // 16) * (width // 16), channels, generator=generator),
        )

    def encode(self, prompt):
        return torch.tensor([[[float(len(prompt))]]]), None

    def _predict_batch(self, latents, t, conds, img_shapes, guidance):
        return {key: torch.ones_like(latents) * (1 + embedding.item() / 10)
                for key, (embedding, _) in conds.items()}

    def decode_latents(self, latents, *args):
        pixels = (latents[0, :, 0].sigmoid() * 255).byte()
        return Image.fromarray(pixels.reshape(self.cfg.token_height, self.cfg.token_width).numpy())


class Prescribed:
    def __init__(self, tool):
        self.tool = tool

    def inspect(self, prompt, image, progress, history):
        if self.tool is None:
            return VLMReport()
        if history["inspection_index"] > 1 or self.tool == "no_op":
            return VLMReport(tool_calls=[ToolCall(tool="no_op", arguments={})])
        args = dict(region={"type": "box", "box": [0.35, 0.35, 0.65, 0.65]},
                    negative="red", timestep_start=progress, timestep_end=0.4)
        if self.tool != "cfg_suppress":
            args["positive"] = "bright blue cup"
        return VLMReport(tool_calls=[ToolCall(tool=self.tool, arguments=args)])


@pytest.fixture
def runner(tmp_path):
    model = TensorRunner(experiment_config("a blue cup", 17, tmp_path / "run", device="cpu"))
    model.load()
    return model


@pytest.mark.parametrize("tool", ["no_op", "cfg_push", "cfg_suppress", "cfg_repaint"])
def test_pair(tmp_path, runner, tool):
    folder = tmp_path / "run"
    run_pair(runner, Prescribed(tool), folder)
    before = json.loads((folder / "baseline.json").read_text())
    after = json.loads((folder / "corrected.json").read_text())
    assert before["metrics"]["vlm_calls"] == 0
    assert after["metrics"]["vlm_calls"] == 4
    assert [r["step"] for r in after["inspections"]] == [7, 16, 24, 33]
    assert not after["controller_errors"]
    with Image.open(folder / "baseline.png") as a, Image.open(folder / "corrected.png") as b:
        assert a.getpixel((0, 0)) == b.getpixel((0, 0))
        assert (a.tobytes() == b.tobytes()) == (tool == "no_op")
    if tool == "cfg_repaint":
        branch = after["inspections"][0]["repaint"]["calls"][0]
        assert branch["target_index"] == 8
        assert branch["outside_mask_max_abs_latent_delta"] == 0
        assert after["metrics"]["scheduler_repaint_lock_steps"] == 42


def test_empty_report_is_not_abstention(tmp_path, runner):
    with pytest.raises(RuntimeError, match="No valid single decision"):
        run_pair(runner, Prescribed(None), tmp_path / "run")
    assert not (tmp_path / "run/corrected.png").exists()
