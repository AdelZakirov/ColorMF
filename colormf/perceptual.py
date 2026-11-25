"""Frozen perceptual losses on differentiable RGB reconstructions."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from kornia.color import lab_to_rgb
import lpips
from transformers import ConvNextV2Model

from .lab import denormalize_L, denormalize_ab


def normalized_lab_to_rgb(L: Tensor, ab: Tensor) -> Tensor:
    """Convert ColorMF normalized LAB to sRGB without clipping model state.

    Kornia 0.8 exposes ``clip=False``. Requiring that interface is deliberate:
    silently using its default hard RGB clipping would discard out-of-gamut
    gradients before they reach predicted chroma.
    """
    lab_physical = torch.cat([denormalize_L(L), denormalize_ab(ab)], dim=1)
    return lab_to_rgb(lab_physical, clip=False)


def sample_crop_boxes(batch: int, height: int, width: int, *, device: torch.device,
                      scale: tuple[float, float] = (0.08, 1.0),
                      ratio: tuple[float, float] = (3 / 4, 4 / 3),
                      generator: Optional[torch.Generator] = None) -> Tensor:
    """Per-example random-resized-crop boxes ``[B, 4]`` = (top, left, height, width).

    Same distribution as the former per-example loop (area fraction and log
    aspect uniform, size clamped to the image), sampled in one call on
    ``device`` so training never waits for the host.
    """
    u = torch.rand(4, batch, device=device, generator=generator)
    area = height * width * (scale[0] + (scale[1] - scale[0]) * u[0])
    log_low, log_high = math.log(ratio[0]), math.log(ratio[1])
    aspect = torch.exp(log_low + (log_high - log_low) * u[1])
    crop_w = torch.sqrt(area * aspect).round().clamp(1, width)
    crop_h = torch.sqrt(area / aspect).round().clamp(1, height)
    top = ((height - crop_h + 1) * u[2]).floor()
    left = ((width - crop_w + 1) * u[3]).floor()
    return torch.stack([top, left, crop_h, crop_w], dim=1)


def _aa_bicubic(x: Tensor) -> Tensor:
    """PyTorch's antialiased bicubic filter (a = -0.5, as in PIL)."""
    a = -0.5
    x = x.abs()
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
    return torch.where(x < 1, near, torch.where(x < 2, far, torch.zeros_like(x)))


def _resize_weights(start: Tensor, length: Tensor, size: int, out_size: int) -> Tensor:
    """One axis of ``jax.image.scale_and_translate(method="cubic", antialias=True)``.

    ``[B, out_size, size]``: output pixel ``i`` of example ``b`` samples the box
    ``[start, start + length)`` at ``start + (i + 0.5) * length / out_size - 0.5``.
    The kernel is stretched when downscaling and may read pixels just outside
    the box; weights are renormalized over the image, as in official pMF.
    """
    scale = (length / out_size)[:, None, None]
    stretch = scale.clamp(min=1.0)
    outputs = torch.arange(out_size, device=start.device, dtype=start.dtype)[None, :, None]
    sample = start[:, None, None] + scale * (outputs + 0.5) - 0.5
    pixels = torch.arange(size, device=start.device, dtype=start.dtype)[None, None, :]
    weights = _aa_bicubic((pixels - sample) / stretch)
    return weights / weights.sum(dim=2, keepdim=True)


def crop_and_resize(images: Tensor, boxes: Tensor, out_size: int = 224) -> Tensor:
    """Resize one box per image to ``out_size``: two batched matmuls.

    Matches official pMF's ``paired_random_resized_crop`` resampling
    (``scale_and_translate`` on the full image, cubic, antialias). Runs in
    float32 outside autocast.
    """
    batch, channels, height, width = images.shape
    with torch.autocast(images.device.type, enabled=False):
        boxes = boxes.float()
        top, left, crop_h, crop_w = boxes.unbind(1)
        rows = _resize_weights(top, crop_h, height, out_size)
        cols = _resize_weights(left, crop_w, width, out_size)
        resized = rows[:, None] @ images.float() @ cols[:, None].transpose(-1, -2)
    return resized


def paired_random_resized_crop(x1: Tensor, x2: Tensor, out_size: int = 224,
                               scale: tuple[float, float] = (0.08, 1.0),
                               ratio: tuple[float, float] = (3 / 4, 4 / 3),
                               generator: Optional[torch.Generator] = None) -> tuple[Tensor, Tensor]:
    """Per-example paired crop matching official pMF auxiliary-loss geometry."""
    if x1.shape != x2.shape:
        raise ValueError("paired crops require equal shapes")
    batch, _, height, width = x1.shape
    boxes = sample_crop_boxes(batch, height, width, device=x1.device, scale=scale,
                              ratio=ratio, generator=generator)
    return crop_and_resize(x1, boxes, out_size), crop_and_resize(x2, boxes, out_size)


class PerceptualLosses:
    """External frozen LPIPS and ConvNeXt-V2 feature loss networks.

    These objects intentionally live outside the generative model state and
    are therefore neither inference dependencies nor checkpoint payload.
    """
    def __init__(self, *, use_lpips: bool, use_convnext: bool,
                 lpips_network: Optional[nn.Module] = None,
                 convnext_network: Optional[nn.Module] = None,
                 compile: bool = False, channels_last: bool = False):
        if use_lpips and lpips_network is None:
            # lpips_j used by official pMF implements the VGG16 backend.
            lpips_network = lpips.LPIPS(net="vgg")
        if use_convnext and convnext_network is None:
            # Cache first: compute nodes may have no internet access.
            try:
                convnext_network = ConvNextV2Model.from_pretrained(
                    "facebook/convnextv2-base-22k-224", local_files_only=True)
            except OSError:
                convnext_network = ConvNextV2Model.from_pretrained(
                    "facebook/convnextv2-base-22k-224")
        self.lpips = lpips_network if use_lpips else None
        self.convnext = convnext_network if use_convnext else None
        for network in (self.lpips, self.convnext):
            if network is not None:
                network.eval()
                for parameter in network.parameters():
                    parameter.requires_grad_(False)
        self.channels_last = channels_last
        # Crop boxes are sampled eagerly (generator objects break Dynamo graphs);
        # everything after them has fixed shapes and compiles as one graph.
        self._losses = torch.compile(self._losses_from_boxes) if compile else self._losses_from_boxes

    def to(self, device: torch.device) -> "PerceptualLosses":
        memory_format = torch.channels_last if self.channels_last else torch.contiguous_format
        for network in (self.lpips, self.convnext):
            if network is not None:
                network.to(device, memory_format=memory_format)
        return self

    def convnext_pooled(self, ab: Tensor, L: Tensor, boxes: Tensor) -> Tensor:
        """Pooled ConvNeXt features ``[B, C]`` of the given crops (energy score,
        ``colormf/energy_score.py``); gradients flow to ``ab``."""
        if self.convnext is None:
            raise ValueError("the energy score needs the ConvNeXt network")
        rgb = crop_and_resize(normalized_lab_to_rgb(L, ab), boxes)
        if self.channels_last:
            rgb = rgb.contiguous(memory_format=torch.channels_last)
        output = self.convnext(pixel_values=rgb * 2 - 1)
        return getattr(output, "pooler_output", output)

    def __call__(self, predicted_ab: Tensor, target_ab: Tensor, L: Tensor, *,
                 generator: Optional[torch.Generator] = None) -> tuple[Tensor, Tensor]:
        batch, _, height, width = predicted_ab.shape
        boxes = sample_crop_boxes(batch, height, width, device=predicted_ab.device,
                                  generator=generator)
        return self._losses(predicted_ab, target_ab, L, boxes)

    def _losses_from_boxes(self, predicted_ab: Tensor, target_ab: Tensor, L: Tensor,
                           boxes: Tensor) -> tuple[Tensor, Tensor]:
        predicted_rgb = crop_and_resize(normalized_lab_to_rgb(L, predicted_ab), boxes)
        target_rgb = crop_and_resize(normalized_lab_to_rgb(L, target_ab), boxes)
        if self.channels_last:
            predicted_rgb = predicted_rgb.contiguous(memory_format=torch.channels_last)
            target_rgb = target_rgb.contiguous(memory_format=torch.channels_last)
        batch = predicted_rgb.shape[0]
        zeros = torch.zeros(batch, device=predicted_rgb.device, dtype=torch.float32)
        if self.lpips is None:
            lpips_values = zeros
        else:
            # The reference LPIPS interface expects RGB in [-1, 1]. clip=False
            # is retained so gamut handling remains at the loss-network boundary.
            lpips_values = self.lpips(predicted_rgb * 2 - 1,
                                       target_rgb * 2 - 1).reshape(batch).float()
        if self.convnext is None:
            convnext_values = zeros
        else:
            # Faithful pMF behavior: its normalized training images are sent
            # directly to the converted ConvNeXt feature extractor.
            predicted_output = self.convnext(pixel_values=predicted_rgb * 2 - 1)
            with torch.no_grad():
                target_output = self.convnext(pixel_values=target_rgb * 2 - 1)
            predicted_features = getattr(predicted_output, "pooler_output", predicted_output)
            target_features = getattr(target_output, "pooler_output", target_output)
            convnext_values = (predicted_features - target_features).float().pow(2).flatten(1).sum(1)
        return lpips_values, convnext_values
