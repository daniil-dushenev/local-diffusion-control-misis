"""Intervention protocol.

An ``Intervention`` is a scheduled, local edit to the denoising trajectory. The
key design choice: an intervention does NOT run the transformer itself. Instead it
declares the conditioning passes it needs (``required_conds``), and the runner
batches every active intervention's passes into a single transformer forward, then
hands the results back via ``delta`` (eps-space) and/or ``post_step`` (latent-space).

This keeps the expensive transformer calls batched and lets identical correction
prompts share a single forward across interventions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class ConditioningRef:
    """One conditioning pass the runner must compute for an intervention.

    ``key`` dedupes passes: two interventions asking for the same correction prompt
    share a single forward. The runner returns a dict {key: noise_pred}.
    """

    key: str
    embeds: torch.Tensor  # (1, txt_seq, D)
    text_ids: torch.Tensor | None  # (1, txt_seq) Qwen prompt attention mask


class Intervention(ABC):
    def __init__(self, *, timestep_start: float, timestep_end: float, strength: float, label: str):
        self.timestep_start = timestep_start
        self.timestep_end = timestep_end
        self.strength = strength
        self.label = label

    def is_active(self, progress: float) -> bool:
        """Progress runs 1.0 (noisy) -> 0.0 (clean); active inside [end, start]."""
        return self.timestep_end <= progress <= self.timestep_start

    def required_conds(self) -> list[ConditioningRef]:
        """Conditioning passes this intervention needs the runner to compute."""
        return []

    @abstractmethod
    def delta(self, noise_by_key: dict[str, torch.Tensor]) -> torch.Tensor:
        """Eps-space correction to add to the base noise prediction. (1, seq, C)."""
        ...

    def post_step(
        self, latents: torch.Tensor, sigma: float, progress: float, steps_remaining: int, generator
    ) -> torch.Tensor:
        """Optional latent-space edit applied after scheduler.step. Default: no-op.

        ``steps_remaining`` is the number of denoising steps left after this one — the real
        measure of regrowth headroom (the shifted schedule makes progress/sigma poor proxies).
        """
        return latents

    def describe(self) -> dict:
        return {
            "label": self.label,
            "type": type(self).__name__,
            "strength": self.strength,
            "timestep_start": self.timestep_start,
            "timestep_end": self.timestep_end,
        }
