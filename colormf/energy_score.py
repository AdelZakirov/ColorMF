"""Energy score of the one-step sampler: a proper scoring rule as a training loss.

For a gray image with ground truth y, two one-step samples x1, x2 (t = 1, r = 0: the actual
sampler, independent noise, omega = 1, full condition) give

    ES = d(x1, y) + d(x2, y) - d(x1, x2),    d = Euclidean distance of pooled ConvNeXt features

(Bouchacourt et al. 2016; De Bortoli et al. 2025, "Distributional Diffusion Models with Scoring
Rules"). Its expectation is minimized by the true conditional distribution, not by its mean: a
regression-style loss on one sample rewards safe, pale colourings, the repulsion term keeps the
samples apart. By the triangle inequality ES >= 0, so the adaptive normalization applies.
Only the sampler output at t = 1 is a sample of p(colour | L); the pMF perceptual terms at
t < 0.8 see the ground truth through the noisy input, so the repulsion would make no sense there.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from .perceptual import sample_crop_boxes


@dataclass
class EnergyScore:
    score: Tensor        # [k] ES per image
    to_target: Tensor    # [k] mean of d(x1, y) and d(x2, y)
    between: Tensor      # [k] d(x1, x2): sample spread in feature space


def one_step_sample(model, L: Tensor, noise: Tensor, semantic: Optional[Tensor] = None) -> Tensor:
    """x = z - u(z, r = 0, t = 1) with z = noise (prior scale included), with gradients."""
    t = torch.ones(noise.shape[0], device=noise.device, dtype=noise.dtype)
    extra = {}
    if getattr(model, "cfg", False):
        extra["omega"] = torch.ones_like(t)
    if semantic is not None:
        extra["semantic"] = semantic
    u, _ = model(noise, L, torch.zeros_like(t), t, return_velocity=False, **extra)
    return noise - u


def _distance(a: Tensor, b: Tensor) -> Tensor:
    # sqrt(. + tiny) keeps the gradient finite when two samples coincide.
    return ((a - b).pow(2).sum(dim=1) + 1e-8).sqrt()


def energy_score(model, perceptual, ab: Tensor, L: Tensor, *, images: int, noise_scale: float,
                 generator: Optional[torch.Generator] = None,
                 semantic: Optional[Tensor] = None, repulsion: bool = True) -> EnergyScore:
    """ES on the first ``images`` examples of the batch (``perceptual``: PerceptualLosses with
    its ConvNeXt network; ``semantic``: encoder tokens of those examples, if the model uses them).
    ``repulsion=False`` drops the -d(x1, x2) term (ablation: only the t = 1 feature distance)."""
    k = min(int(images), ab.shape[0])
    target, gray = ab[:k], L[:k]
    shape = (2 * k, *target.shape[1:])
    noise = torch.randn(shape, device=ab.device, dtype=ab.dtype, generator=generator) * noise_scale
    sem = None if semantic is None else torch.cat([semantic[:k], semantic[:k]])
    samples = one_step_sample(model, torch.cat([gray, gray]), noise, sem)
    boxes = sample_crop_boxes(k, ab.shape[-2], ab.shape[-1], device=ab.device, generator=generator)
    features = perceptual.convnext_pooled(torch.cat([samples, target]),
                                          torch.cat([gray, gray, gray]), boxes.repeat(3, 1))
    first, second, truth = features.float().split(k)
    truth = truth.detach()
    d1, d2, d12 = _distance(first, truth), _distance(second, truth), _distance(first, second)
    score = d1 + d2 - d12 if repulsion else d1 + d2
    return EnergyScore(score=score, to_target=0.5 * (d1 + d2), between=d12.detach())
