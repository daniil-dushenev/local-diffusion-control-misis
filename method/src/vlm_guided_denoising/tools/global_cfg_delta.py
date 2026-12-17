"""global_cfg_delta: unmasked nudge of the CFG direction.

Same correction direction as masked_cfg but applied to the whole frame (no mask).
Useful when the VLM judges a global issue (e.g. overall style/lighting) rather than
a localized object error.
"""

from __future__ import annotations

import torch

from .base import ConditioningRef, Intervention


class GlobalCFGDeltaIntervention(Intervention):
    def __init__(
        self,
        *,
        pos_key: str,
        neg_key: str,
        pos_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        strength: float,
        cfg_scale: float,
        timestep_start: float,
        timestep_end: float,
        label: str,
    ):
        super().__init__(
            timestep_start=timestep_start,
            timestep_end=timestep_end,
            strength=strength,
            label=label,
        )
        self.pos_key = pos_key
        self.neg_key = neg_key
        self.pos_embeds = pos_embeds
        self.neg_embeds = neg_embeds
        self.pos_ids = pos_ids
        self.neg_ids = neg_ids
        self.cfg_scale = cfg_scale

    def required_conds(self) -> list[ConditioningRef]:
        return [
            ConditioningRef(self.pos_key, self.pos_embeds, self.pos_ids),
            ConditioningRef(self.neg_key, self.neg_embeds, self.neg_ids),
        ]

    def delta(self, noise_by_key: dict[str, torch.Tensor]) -> torch.Tensor:
        direction = noise_by_key[self.pos_key] - noise_by_key[self.neg_key]
        return self.strength * self.cfg_scale * direction
