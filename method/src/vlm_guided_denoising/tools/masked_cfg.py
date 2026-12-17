"""masked_cfg: the core local correction.

Adds a CFG-style correction direction (eps_corr_pos - eps_corr_neg) only inside a
soft latent mask, scheduled over a timestep window:

    eps += strength * mask * (eps_corr_pos - eps_corr_neg)

The two correction passes are declared via ``required_conds`` so the runner batches
them; ``delta`` then assembles the masked correction from the results.
"""

from __future__ import annotations

import torch

from .base import ConditioningRef, Intervention


class MaskedCFGIntervention(Intervention):
    def __init__(
        self,
        *,
        pos_key: str,
        neg_key: str,
        pos_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        mask_token: torch.Tensor,  # (1, seq, 1)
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
        self.mask_token = mask_token
        self.cfg_scale = cfg_scale

    def required_conds(self) -> list[ConditioningRef]:
        return [
            ConditioningRef(self.pos_key, self.pos_embeds, self.pos_ids),
            ConditioningRef(self.neg_key, self.neg_embeds, self.neg_ids),
        ]

    def delta(self, noise_by_key: dict[str, torch.Tensor]) -> torch.Tensor:
        # Scale by cfg_scale so the correction lives on the same magnitude as the base
        # CFG steering term `cfg_scale*(pos-neg)`. Without it the raw direction is ~2% of
        # the velocity norm and has no visible effect.
        direction = noise_by_key[self.pos_key] - noise_by_key[self.neg_key]
        return self.strength * self.cfg_scale * self.mask_token.to(direction.dtype) * direction
