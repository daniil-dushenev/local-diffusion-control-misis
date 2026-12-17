"""GPT multimodal inspectors through KIE's Responses-compatible API."""

from __future__ import annotations

import base64
import copy
import io
import json
import os
import time

import requests
from PIL import Image

from . import vlm_inspector as base
from .schemas import VLMReport


class KIEGPTVLMInspector(base.VLMInspector):
    URL = "https://api.kie.ai/codex/v1/responses"

    def __init__(
        self,
        model: str = "gpt-5-5",
        api_key: str | None = None,
        preview_size: int = 768,
        timeout: int = 300,
        reasoning_effort: str = "high",
        system_prompt_addendum: str = "",
        system_prompt_override: str = "",
        unrestricted_direct_cfg: bool = False,
        local_tools_only: bool = False,
        local_strength_bounds: bool = True,
        local_repaint_min_progress: float = 0.0,
        local_max_tool_calls: int = 3,
        allow_repeated_repaint: bool = False,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("KIE_API_KEY") or os.environ.get("KIE_TOKEN")
        if not self.api_key:
            raise RuntimeError("KIE key not set. Put KIE_API_KEY in the environment.")
        self.preview_size = preview_size
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.system_prompt_addendum = system_prompt_addendum.strip()
        self.system_prompt_override = system_prompt_override.strip()
        self.unrestricted_direct_cfg = unrestricted_direct_cfg
        self.local_tools_only = local_tools_only
        self.local_strength_bounds = local_strength_bounds
        self.local_repaint_min_progress = local_repaint_min_progress
        self.local_max_tool_calls = local_max_tool_calls
        self.allow_repeated_repaint = allow_repeated_repaint
        self.url = os.environ.get("KIE_GPT_URL", self.URL)
        self.last_usage: dict = {}
        self.last_credits_consumed = 0.0

    def inspect(
        self,
        prompt: str,
        image: Image.Image,
        progress: float,
        history: dict | None = None,
    ) -> VLMReport:
        self.last_usage = {}
        self.last_credits_consumed = 0.0
        effective_history = dict(history or {})
        history_text = (
            self._observational_history_text(effective_history)
            if self.unrestricted_direct_cfg
            else self._history_text(effective_history, allow_repeated_repaint=self.allow_repeated_repaint)
        )
        available_tools = (
            ["cfg_push", "cfg_repaint", "cfg_suppress", "no_op"]
            if self.local_tools_only
            else base.DIRECT_CFG_TOOLS
        )
        if (
            self.local_tools_only
            and progress < self.local_repaint_min_progress
        ):
            available_tools = [tool for tool in available_tools if tool != "cfg_repaint"]
        audit_text = (
            "Inspect the visible trajectory against every explicit target requirement. Treat history as "
            "observational evidence, not as a restriction. Choose any causal edit or combination of edits "
            "that is most likely to improve the final image. Do not be timid about changing an image that "
            "is visibly wrong.\n"
            if self.unrestricted_direct_cfg
            else
            "Inspect every explicit relation and exclusion literally. Audit object inventory, count, "
            "attribute binding, topology, geometry, contact, perspective, light/shadow, object integrity, "
            "and all prominent functional text. For posters, ads, interfaces, signs, labels, and packaging, "
            "pseudotext is a critical defect even when exact copy is unspecified.\n"
            "Before no_op, state concrete visual evidence for every requirement. At early recognizable "
            "progress prefer one decisive tight repaint over repeated weak pushes. Respect tool history and "
            "never repeat an overlapping repaint.\n"
        )
        user_text = (
            f"Target prompt: {prompt}\n"
            f"Denoising progress: {progress:.2f} (1.0=start, 0.0=final). "
            f"Use timestep_start={progress:.2f} so corrections begin now.\n"
            f"Available tools: {available_tools}.\n"
            f"{audit_text}"
            f"{self._extra_user_context(prompt, image, progress)}"
            f"{history_text}\n"
            "Call submit_vlm_report exactly once. Return no prose outside the function call."
        )
        preview = image.convert("RGB")
        if self.preview_size:
            preview.thumbnail((self.preview_size, self.preview_size))
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=92)
        image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        schema = base.DIRECT_CFG_REPORT_JSON_SCHEMA["schema"]
        if self.local_tools_only:
            schema = copy.deepcopy(schema)
            item_schema = schema["properties"]["tool_calls"]["items"]
            item_schema["anyOf"] = [
                branch for branch in item_schema["anyOf"]
                if branch["properties"]["tool"]["enum"][0] in available_tools
            ]
            schema["properties"]["tool_calls"]["maxItems"] = self.local_max_tool_calls
            # Local-only mode must remain a surgical edit mode. Constrain amplitudes in
            # the strict response schema so a collection of boxes cannot approximate a
            # destructive full-scene rewrite.
            if self.local_strength_bounds:
                for branch in item_schema["anyOf"]:
                    tool = branch["properties"]["tool"]["enum"][0]
                    properties = branch["properties"]["arguments"]["properties"]
                    if tool == "cfg_repaint":
                        # The compact live schema hides actuator strengths. Keep
                        # this compatible with archived schemas that still expose them.
                        if "repaint_strength" in properties:
                            properties["repaint_strength"].update({"minimum": 0.2, "maximum": 0.6})
                        if "cfg_strength" in properties:
                            properties["cfg_strength"].update({"minimum": 0.1, "maximum": 1.2})
                    elif tool in {"cfg_push", "cfg_suppress"}:
                        properties["strength"].update({"minimum": 0.1, "maximum": 1.2})
        instructions = self.system_prompt_override or base.DIRECT_CFG_SYSTEM_PROMPT
        if self.system_prompt_addendum:
            instructions += "\n\n" + self.system_prompt_addendum
        payload = {
            "model": self.model,
            "stream": False,
            "instructions": instructions,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_text},
                    {"type": "input_image", "image_url": image_url},
                ],
            }],
            "tools": [{
                "type": "function",
                "name": "submit_vlm_report",
                "description": "Return the visual inspection and direct-CFG actions.",
                "parameters": schema,
                "strict": True,
            }],
            "tool_choice": {"type": "function", "name": "submit_vlm_report"},
            "reasoning": {"effort": self.reasoning_effort},
        }
        last_error = None
        for attempt in range(3):
            try:
                obj = self._post_function(payload)
                if self.unrestricted_direct_cfg:
                    self._normalize_pixel_boxes(obj, image.width, image.height)
                return self._parse(
                    json.dumps(obj, ensure_ascii=False),
                    available_tools=available_tools,
                    progress=progress,
                )
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1 << attempt)
        return VLMReport(analysis=f"(KIE GPT inspector failed after 3 attempts: {last_error})")

    def _extra_user_context(self, prompt: str, image: Image.Image, progress: float) -> str:
        return ""

    @staticmethod
    def _normalize_pixel_boxes(obj: dict, image_width: int, image_height: int) -> None:
        """Normalize pixel-space boxes before Pydantic's typo-oriented coercion runs."""
        for tool_call in obj.get("tool_calls") or []:
            arguments = tool_call.get("arguments") or {}
            region = arguments.get("region") or arguments.get("mask") or {}
            direct_bbox = arguments.get("bbox")
            box = direct_bbox if isinstance(direct_bbox, list) else (
                region.get("box") if isinstance(region, dict) else None
            )
            if not isinstance(box, list) or len(box) != 4:
                continue
            try:
                coords = [float(value) for value in box]
            except (TypeError, ValueError):
                continue
            if not any(abs(value) > 1.0 for value in coords):
                continue
            x1, y1, x2, y2 = coords
            normalized = [
                max(0.0, min(1.0, x1 / image_width)),
                max(0.0, min(1.0, y1 / image_height)),
                max(0.0, min(1.0, x2 / image_width)),
                max(0.0, min(1.0, y2 / image_height)),
            ]
            if isinstance(direct_bbox, list):
                arguments["bbox"] = normalized
            else:
                region["box"] = normalized

    @staticmethod
    def _observational_history_text(history: dict) -> str:
        parts: list[str] = []
        schedule = history.get("inspection_schedule") or []
        remaining = history.get("remaining_inspection_points") or []
        index = history.get("inspection_index")
        total = history.get("inspection_total")
        if index is not None and total is not None:
            parts.append(
                f"Inspection schedule: call {index}/{total}; all points={schedule}; future points={remaining}."
            )
        active = history.get("active_interventions") or []
        if active:
            parts.append("Currently active corrections: " + "; ".join(str(x) for x in active) + ".")
        recent = history.get("recent_tool_calls") or []
        if recent:
            parts.append("Previous requested calls: " + json.dumps(recent, ensure_ascii=False) + ".")
        findings = history.get("recent_findings") or []
        if findings:
            parts.append("Previous observations: " + " | ".join(str(x) for x in findings) + ".")
        return "\n".join(parts)

    def _post_function(self, payload: dict) -> dict:
        return self._post_named_function(payload, "submit_vlm_report")

    def _post_named_function(self, payload: dict, function_name: str) -> dict:
        response = requests.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "User-Agent": "vlm-guided-correction/0.1 (gpt-inspector)",
            },
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        usage = dict(data.get("usage") or {})
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            self.last_usage[key] = int(self.last_usage.get(key, 0) or 0) + int(
                usage.get(key, 0) or 0
            )
        try:
            self.last_credits_consumed += float(data.get("credits_consumed") or 0.0)
        except (TypeError, ValueError):
            pass
        for item in data.get("output", []) or []:
            if item.get("type") == "function_call" and item.get("name") == function_name:
                arguments = item.get("arguments") or "{}"
                value = json.loads(arguments) if isinstance(arguments, str) else arguments
                if isinstance(value, dict):
                    return value
        raise RuntimeError(f"GPT response has no {function_name} call: {str(data)[:800]}")


CAPTION_REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["literal_description", "visual_quality", "possible_problems", "uncertainties"],
    "properties": {
        "literal_description": {"type": "string"},
        "visual_quality": {"type": "string"},
        "possible_problems": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "observation", "confidence"],
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "color_material", "lighting_shadow", "inventory_count", "object_identity",
                            "relation_logic", "geometry_anatomy", "composition_perspective",
                            "artifact_quality", "functional_text", "other",
                        ],
                    },
                    "observation": {"type": "string"},
                    "confidence": {"type": "number"},
                },
            },
        },
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
}


class KIECaptionerPlannerInspector(KIEGPTVLMInspector):
    """Two-pass inspector: box-free caption/critique, then image-aware tool planning."""

    def __init__(
        self,
        *args,
        caption_include_target: bool = False,
        caption_model: str = "",
        caption_reasoning_effort: str = "",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.caption_include_target = caption_include_target
        self.caption_model = caption_model or self.model
        self.caption_reasoning_effort = caption_reasoning_effort or self.reasoning_effort
        self.last_caption_report: dict = {}
        self.last_caption_usage: dict = {}
        self.last_caption_credits = 0.0
        self.last_planner_usage: dict = {}
        self.last_planner_credits = 0.0

    def inspect(
        self,
        prompt: str,
        image: Image.Image,
        progress: float,
        history: dict | None = None,
    ) -> VLMReport:
        self.last_caption_report = {}
        self.last_caption_usage = {}
        self.last_caption_credits = 0.0
        self.last_planner_usage = {}
        self.last_planner_credits = 0.0
        report = super().inspect(prompt, image, progress, history)
        self.last_planner_usage = {
            key: max(0, int(self.last_usage.get(key, 0) or 0) - int(self.last_caption_usage.get(key, 0) or 0))
            for key in {"input_tokens", "output_tokens", "total_tokens"}
        }
        self.last_planner_credits = max(0.0, self.last_credits_consumed - self.last_caption_credits)
        if not self.last_caption_report:
            return report
        caption_text = json.dumps(self.last_caption_report, ensure_ascii=False, sort_keys=True)
        return report.model_copy(update={
            "analysis": f"CAPTIONER_REPORT: {caption_text}\nINSPECTOR_ANALYSIS: {report.analysis}"
        })

    def _extra_user_context(self, prompt: str, image: Image.Image, progress: float) -> str:
        preview = image.convert("RGB")
        if self.preview_size:
            preview.thumbnail((self.preview_size, self.preview_size))
        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG", quality=92)
        image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        target_context = (
            f"Intended target: {prompt}\n"
            if self.caption_include_target
            else "No target is provided to this captioner.\n"
        )
        caption_prompt = (
            f"Denoising progress: {progress:.2f} (1.0=noisy start, 0.0=clean final).\n"
            f"{target_context}"
            "Describe what is visibly present and list plausible problems. Audit all dimensions evenly: colors and "
            "materials, lighting and shadows, inventory and count, object identity, spatial/causal logic, geometry "
            "and anatomy, composition and perspective, artifacts and image quality, and functional text when present. "
            "Do not privilege counting or any benchmark category. Count only when distinct visible instances make an "
            "integer naturally supportable; otherwise use qualitative language and state uncertainty. Do not propose "
            "edits, tools, masks, boxes, coordinates, strengths, or denoising actions. Ground every claim in pixels."
        )
        payload = {
            "model": self.caption_model,
            "stream": False,
            "instructions": (
                "You are a general-purpose visual captioner and critic. Produce a balanced pixel-grounded audit, "
                "not an action plan. Never return spatial coordinates or tool calls."
            ),
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": caption_prompt},
                    {"type": "input_image", "image_url": image_url},
                ],
            }],
            "tools": [{
                "type": "function",
                "name": "submit_caption_report",
                "description": "Return a box-free general visual description and critique.",
                "parameters": CAPTION_REPORT_SCHEMA,
                "strict": True,
            }],
            "tool_choice": {"type": "function", "name": "submit_caption_report"},
            "reasoning": {"effort": self.caption_reasoning_effort},
        }
        last_error = None
        for attempt in range(3):
            try:
                usage_before = dict(self.last_usage)
                credits_before = self.last_credits_consumed
                self.last_caption_report = self._post_named_function(payload, "submit_caption_report")
                self.last_caption_usage = {
                    key: max(0, int(self.last_usage.get(key, 0) or 0) - int(usage_before.get(key, 0) or 0))
                    for key in {"input_tokens", "output_tokens", "total_tokens"}
                }
                self.last_caption_credits = max(0.0, self.last_credits_consumed - credits_before)
                return "Frozen captioner report (no boxes/tools): " + json.dumps(
                    self.last_caption_report, ensure_ascii=False
                ) + "\n"
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1 << attempt)
        self.last_caption_report = {"error": f"captioner failed after 3 attempts: {last_error}"}
        return "Captioner unavailable; inspect the attached pixels directly.\n"
