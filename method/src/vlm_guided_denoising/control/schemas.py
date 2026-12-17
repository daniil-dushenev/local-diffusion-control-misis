"""Strict schemas for VLM reports and denoising tool calls.

These are the contract between the inspector and the controller. The VLM
returns JSON matching ``VLMReport``; the controller validates it here before
compiling interventions, so a malformed tool call never reaches the denoiser.

Coordinate convention: all mask boxes are normalized to ``[0, 1]`` as
``[x1, y1, x2, y2]`` (origin top-left). Timesteps use normalized progress where
``1.0`` is the noisy start and ``0.0`` is the final image.
"""

from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

ToolName = Literal[
    "cfg_push",
    "cfg_repaint",
    "cfg_suppress",
    "cfg_global",
    "no_op",
]


class BoxMask(BaseModel):
    type: Literal["box"] = "box"
    box: list[float] = Field(..., description="[x1,y1,x2,y2] normalized to [0,1]")

    @field_validator("box", mode="before")
    @classmethod
    def _coerce_box(cls, v):
        # Structured output guarantees numbers but not range: VLMs sometimes drop a decimal
        # ("55" for 0.55) or use a 0-100 / 0-1000 scale. Pull each coord into [0,1] by
        # repeated /10, then clamp. So [0.35, 55, 0.55, 0.75] -> [0.35, 0.55, 0.55, 0.75].
        if not isinstance(v, (list, tuple)) or len(v) != 4:
            return v
        try:
            coords = [float(c) for c in v]
        except (TypeError, ValueError):
            return v
        in_range = [abs(c) <= 1.0 for c in coords]
        clamp = lambda c: max(0.0, min(1.0, c))
        if all(in_range):
            return [clamp(c) for c in coords]
        if any(in_range):
            # Mixed: a per-coordinate typo (dropped decimal, e.g. 55 -> 0.55). Fix outliers only.
            out = []
            for c in coords:
                n = 0
                while abs(c) > 1.0 and n < 4:
                    c /= 10.0
                    n += 1
                out.append(clamp(c))
            return out
        # All out of range: a uniform scale (0-100 / 0-1000). Divide all by one factor.
        m = max(abs(c) for c in coords)
        div = 1.0
        while m / div > 1.0:
            div *= 10.0
        return [clamp(c / div) for c in coords]

    @field_validator("box")
    @classmethod
    def _check_box(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("box must have exactly 4 values [x1,y1,x2,y2]")
        x1, y1, x2, y2 = v
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"box must have x2>x1 and y2>y1, got {v}")
        return v


MaskSpec = BoxMask


class TimestepRange(BaseModel):
    timestep_start: float = Field(..., ge=0.0, le=1.0, description="active from this progress (noisy side)")
    timestep_end: float = Field(..., ge=0.0, le=1.0, description="active until this progress (clean side)")

    @model_validator(mode="after")
    def _check_order(self) -> "TimestepRange":
        # Progress decreases over time (1.0 -> 0.0), so start should be >= end.
        if self.timestep_start < self.timestep_end:
            raise ValueError(
                f"timestep_start ({self.timestep_start}) must be >= timestep_end "
                f"({self.timestep_end}); progress runs 1.0->0.0"
            )
        return self


class CFGPushArgs(TimestepRange):
    """Direct local CFG push: eps += mask * strength * (eps_pos - eps_neg)."""

    region: MaskSpec
    positive: str
    negative: str = ""
    preserve: str = ""
    strength: float = Field(0.8, description="clamped to cfg.strength_min..max at compile time")


class CFGRepaintArgs(TimestepRange):
    """Local object redraw with runtime-owned actuator strength and mask softness.

    ``repaint_strength`` and ``cfg_strength`` remain optional for replaying old
    traces. The live inspector schema intentionally hides them and lets the
    runtime apply calibrated defaults.
    """

    region: MaskSpec
    positive: str
    negative: str = ""
    preserve: str = ""
    repaint_strength: float | None = None
    cfg_strength: float | None = None
    # Removal-style call: the branch sees only ``positive`` (no scene prompt) and the guide
    # after it only pushes away from ``negative``. Run-level settings still apply when unset.
    local_only: bool = False


class CFGSuppressArgs(TimestepRange):
    """Direct local negative steering: suppress an unwanted concept in a region."""

    region: MaskSpec
    negative: str
    preserve: str = ""
    strength: float = Field(0.9, description="clamped to cfg.strength_min..max at compile time")


class CFGGlobalArgs(TimestepRange):
    """Direct global CFG push: eps += strength * (eps_pos - eps_neg)."""

    positive: str
    negative: str = ""
    preserve: str = ""
    strength: float = 0.3


class NoOpArgs(BaseModel):
    reason: str = "already_correct"
    confidence: float = Field(0.5, ge=0.0, le=1.0)


class ToolCall(BaseModel):
    tool: ToolName
    arguments: dict

    def parsed_args(
        self,
    ) -> Union[
        CFGPushArgs,
        CFGRepaintArgs,
        CFGSuppressArgs,
        CFGGlobalArgs,
        NoOpArgs,
    ]:
        """Validate ``arguments`` against the schema for ``tool``."""
        mapping = {
            "cfg_push": CFGPushArgs,
            "cfg_repaint": CFGRepaintArgs,
            "cfg_suppress": CFGSuppressArgs,
            "cfg_global": CFGGlobalArgs,
            "no_op": NoOpArgs,
        }
        return mapping[self.tool].model_validate(self.arguments)


class Violation(BaseModel):
    type: str = "generic"
    object: str = ""
    severity: float = 0.5
    region_hint: str = ""
    desired_state: str = ""

    @field_validator("type", "object", "region_hint", "desired_state", mode="before")
    @classmethod
    def _coerce_str(cls, v):
        # VLMs sometimes put a bbox list or number where a string is expected
        # (e.g. region_hint=[0.3,0.5,0.7,0.9]). Stringify instead of failing the report.
        if v is None:
            return ""
        if isinstance(v, str):
            return v
        if isinstance(v, (list, tuple)):
            return ", ".join(str(x) for x in v)
        return str(v)

    @field_validator("severity", mode="before")
    @classmethod
    def _coerce_severity(cls, v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, f))


class VLMReport(BaseModel):
    analysis: str = ""
    violations: list[Violation] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
