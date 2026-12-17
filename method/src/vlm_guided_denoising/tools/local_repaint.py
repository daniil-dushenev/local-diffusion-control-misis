"""local_repaint: dissolve a masked region ONCE so it regrows.

Intent: to remove a spurious/malformed detail (extra finger, duplicated object), blend
fresh noise into the masked region a SINGLE time, early enough that the remaining
denoising steps (steered by any accompanying masked_cfg) regrow that area cleanly.

Why one-shot + an early guard: the original version re-noised on *every* active step,
including the last ones. Noise injected late has no denoising steps left to resolve it,
so it survives into the final image as a grainy blob ("noise instead of fingers"). We
therefore fire exactly once, on the first active step, and only while ``sigma`` is high
enough that there is room to regrow; if it is already too late we skip (leaving the
region untouched is better than leaving raw noise). This is a latent-space edit applied
via ``post_step``; its eps-space ``delta`` is zero.
"""

from __future__ import annotations

import torch

from vlm_guided_denoising.runtime.utils import randn_like_on
from .base import ConditioningRef, Intervention


class LocalRepaintIntervention(Intervention):
    # Guard by the NUMBER OF REMAINING STEPS (regrowth headroom). The shifted schedule makes both
    # sigma and step-fraction progress poor proxies: at the last step sigma is still ~0.4 and
    # progress is ~0, yet there is no step budget left to regrow a re-noised region (-> grain).
    # Need at least this many steps after the repaint to resolve cleanly.
    MIN_STEPS_TO_REGROW = 4
    FULL_REGROW_STEPS = 10  # at/above this many remaining steps, allow the strongest reset
    MAX_NOISE_FRAC = 0.75

    def __init__(
        self,
        *,
        mask_token: torch.Tensor,  # (1, seq, 1)
        strength: float,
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
        self.mask_token = mask_token
        self._fired = False

    def delta(self, noise_by_key: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.zeros(())

    def post_step(
        self, latents: torch.Tensor, sigma: float, progress: float, steps_remaining: int, generator
    ) -> torch.Tensor:
        if self._fired:
            return latents
        self._fired = True
        if steps_remaining < self.MIN_STEPS_TO_REGROW:
            # Not enough step budget to regrow — re-noising now would persist as grain.
            # Better to leave the region (masked_cfg still steers it) than wreck it.
            return latents
        noise = randn_like_on(latents, generator)
        # Self-scaling reset: more remaining steps -> stronger reset (more room to regrow).
        room = max(0.0, min(1.0, steps_remaining / self.FULL_REGROW_STEPS))
        frac = min(self.MAX_NOISE_FRAC, float(self.strength)) * (0.4 + 0.6 * room)
        a = frac * self.mask_token.to(latents.dtype)
        return latents * (1 - a) + noise * a

    def describe(self) -> dict:
        d = super().describe()
        d["note"] = "one-shot masked re-noise (early only) so the region regrows"
        return d


class SchedulerRepaintIntervention(Intervention):
    """Marker carrying a local prompt for a runner-managed masked restart branch."""

    def __init__(
        self,
        *,
        mask_token: torch.Tensor,
        strength: float,
        cfg_strength: float,
        pos: ConditioningRef,
        neg: ConditioningRef,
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
        self.mask_token = mask_token
        self.cfg_strength = cfg_strength
        self.pos = pos
        self.neg = neg

    def delta(self, noise_by_key: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.zeros((), device=self.mask_token.device, dtype=self.mask_token.dtype)

    def describe(self) -> dict:
        record = super().describe()
        record.update(
            {
                "backend": "scheduler_restart",
                "cfg_strength": self.cfg_strength,
                "note": "ordinary-checkpoint scheduler-consistent masked subtrajectory",
            }
        )
        return record
