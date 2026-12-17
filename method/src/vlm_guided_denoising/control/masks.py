"""Mask provider: turn a normalized box into a soft latent-space token mask.

Resolution chain for Qwen-Image (square, side = R):
    image  R x R
      | VAE /8
    latent (R/8) x (R/8)
      | 2x2 patch packing
    token grid (R/16) x (R/16)
      | _pack_latents: row-major over (h, w)
    packed latent (B, seq_len, C),  seq_len = (R/16)^2

So a mask for the packed latent must be built on the (R/16, R/16) token grid and
flattened ROW-MAJOR (token index = h * W + w) to line up with ``_pack_latents``.
The output is broadcast as ``(1, seq_len, 1)`` so it multiplies every channel of
the ``(B, seq_len, C)`` noise prediction.

``BoxMaskProvider`` builds a soft rectangle; ``ImageMaskProvider`` uses a frozen pixel
mask (e.g. an object-shaped SAM mask) through ``downsample_to_tokens``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .schemas import BoxMask, MaskSpec


def _gaussian_kernel1d(sigma: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(round(3 * sigma)))
    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(xs**2) / (2 * sigma * sigma))
    return k / k.sum()


def _soften(mask2d: torch.Tensor, blur: float, dilate: int) -> torch.Tensor:
    """Dilate then gaussian-blur a 2D mask (H, W) in [0,1] to avoid hard seams."""
    m = mask2d[None, None]  # (1,1,H,W)
    if dilate and dilate > 0:
        k = 2 * dilate + 1
        m = F.max_pool2d(m, kernel_size=k, stride=1, padding=dilate)
    if blur and blur > 0:
        ker = _gaussian_kernel1d(blur, m.device, m.dtype)
        pad = (ker.numel() - 1) // 2
        # separable blur: horizontal then vertical
        m = F.conv2d(m, ker.view(1, 1, 1, -1), padding=(0, pad))
        m = F.conv2d(m, ker.view(1, 1, -1, 1), padding=(pad, 0))
    m = m.clamp(0, 1)
    return m[0, 0]


class MaskProvider(ABC):
    """Returns a packed token mask of shape (1, seq_len, 1)."""

    @abstractmethod
    def get_token_mask(
        self,
        spec: MaskSpec,
        token_h: int,
        token_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ...

    @staticmethod
    def flatten_to_tokens(mask2d: torch.Tensor) -> torch.Tensor:
        """(H, W) -> (1, H*W, 1), row-major to match `_pack_latents`."""
        return mask2d.reshape(-1)[None, :, None]

    @staticmethod
    def downsample_to_tokens(
        pixel_mask: torch.Tensor, token_h: int, token_w: int
    ) -> torch.Tensor:
        """Hook for SAM/GroundingDINO: (H_pix, W_pix) in [0,1] -> (token_h, token_w)."""
        m = pixel_mask[None, None].float()
        m = F.interpolate(m, size=(token_h, token_w), mode="area")
        return m[0, 0]


class BoxMaskProvider(MaskProvider):
    def __init__(self, blur: float = 1.5, dilate: int = 1):
        self.blur = blur
        self.dilate = dilate

    def get_token_mask(
        self,
        spec: MaskSpec,
        token_h: int,
        token_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        box = self._extract_box(spec)
        x1, y1, x2, y2 = box
        # normalized [0,1] -> token grid indices
        c1 = int(math.floor(x1 * token_w))
        c2 = int(math.ceil(x2 * token_w))
        r1 = int(math.floor(y1 * token_h))
        r2 = int(math.ceil(y2 * token_h))
        c1, c2 = max(0, c1), min(token_w, max(c1 + 1, c2))
        r1, r2 = max(0, r1), min(token_h, max(r1 + 1, r2))

        mask2d = torch.zeros((token_h, token_w), device=device, dtype=torch.float32)
        mask2d[r1:r2, c1:c2] = 1.0
        mask2d = _soften(mask2d, self.blur, self.dilate)
        return self.flatten_to_tokens(mask2d).to(dtype)

    @staticmethod
    def _extract_box(spec: MaskSpec) -> list[float]:
        if isinstance(spec, BoxMask):
            return spec.box
        raise TypeError(f"unsupported mask spec: {type(spec)}")


class ImageMaskProvider(MaskProvider):
    """Use a frozen pixel mask while retaining the normal tool-call region schema."""

    def __init__(self, path: str | Path, blur: float = 0.0, dilate: int = 0):
        image = Image.open(path).convert("L")
        width, height = image.size
        self.pixel_mask = (
            torch.tensor(list(image.getdata()), dtype=torch.float32).reshape(height, width)
            / 255.0
        )
        self.blur = blur
        self.dilate = dilate

    def get_token_mask(
        self,
        spec: MaskSpec,
        token_h: int,
        token_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        del spec
        mask2d = self.downsample_to_tokens(self.pixel_mask, token_h, token_w).to(device)
        mask2d = _soften(mask2d, self.blur, self.dilate)
        return self.flatten_to_tokens(mask2d).to(dtype)
