"""Small shared helpers (device-safe RNG, image conversion)."""

from __future__ import annotations

import torch


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a seeded generator.

    MPS does not support ``torch.Generator(device="mps")`` reliably, so we seed a
    CPU generator and let ``randn_tensor``-style code generate on CPU then move.
    This matches how diffusers handles MPS and keeps seeds reproducible across
    CUDA and MPS.
    """
    if device.type == "cuda":
        g = torch.Generator(device="cuda")
    else:
        g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def randn_like_on(x: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """randn with x's shape/dtype, placed on x.device, MPS-safe."""
    if x.device.type == "mps":
        n = torch.randn(x.shape, generator=generator, dtype=x.dtype, device="cpu")
        return n.to(x.device)
    return torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
