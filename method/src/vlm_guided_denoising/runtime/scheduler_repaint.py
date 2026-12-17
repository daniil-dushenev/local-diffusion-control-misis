"""Pure tensor helpers for scheduler-consistent local repaint branches."""

from __future__ import annotations

import math

import torch


def restart_start_index(
    target_index: int,
    strength: float,
    max_restart_steps: int,
    min_restart_steps: int,
) -> int:
    """Map repaint strength to a bounded number of earlier schedule intervals."""
    if target_index < 1:
        return 0
    normalized = max(0.0, min(1.0, float(strength)))
    steps = max(min_restart_steps, int(math.ceil(max_restart_steps * normalized)))
    return max(0, target_index - steps)


def flow_match_scale_noise(
    clean: torch.Tensor, noise: torch.Tensor, sigma: float | torch.Tensor
) -> torch.Tensor:
    """FlowMatchEuler forward process: x_sigma = sigma*noise + (1-sigma)*x0."""
    sigma_tensor = torch.as_tensor(sigma, device=clean.device, dtype=clean.dtype)
    return sigma_tensor * noise + (1.0 - sigma_tensor) * clean


def harmonic_fill(
    clean: torch.Tensor, mask: torch.Tensor, height: int, width: int, iters: int = 600
) -> torch.Tensor:
    """Replace the masked tokens of a clean-latent estimate by a smooth blend of their surroundings.

    A repaint branch starts from ``sigma*noise + (1-sigma)*x0``. With a shallow restart the
    object inside the mask survives through the ``x0`` term; with a deep one it is erased but
    the region comes back flat. Filling the hole in ``x0`` first (Laplace interpolation on the
    token grid, one channel at a time) removes the object from the source, so a shallow
    restart only has to add texture. Tokens outside the mask are returned untouched.
    """
    b, n, c = clean.shape
    if n != height * width:
        raise ValueError("token count does not match the token grid")
    grid = clean.float().transpose(1, 2).reshape(b, c, height, width)
    hole = mask.float().reshape(-1, 1, height, width) > 0.5
    if not bool(hole.any()) or bool(hole.all()):
        return clean
    known = (~hole).float()
    mean = (grid * known).sum(dim=(2, 3), keepdim=True) / known.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    x = torch.where(hole, mean, grid)
    for _ in range(iters):
        pad = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate")
        avg = (pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1] + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:]) / 4.0
        x = torch.where(hole, avg, grid)
    return x.reshape(b, c, n).transpose(1, 2).to(clean.dtype)


def reference_lock(
    local: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Apply a local branch while preserving the reference exactly where mask is zero."""
    weight = mask.to(device=local.device, dtype=local.dtype)
    return weight * local + (1.0 - weight) * reference


def outside_max_abs_delta(
    candidate: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor
) -> float:
    outside = mask.to(device=candidate.device) <= 0
    outside = outside.expand_as(candidate)
    if not torch.any(outside):
        return 0.0
    return float(torch.max(torch.abs(candidate.float() - reference.float())[outside]).item())
