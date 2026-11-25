"""GPU ports of the scikit-image pixel metrics used by the protocol (PSNR, SSIM, CIEDE2000).

Each function follows the scikit-image code path operation by operation (dtypes,
constants, masks, filter order). Per-image means use a fixed pairwise tree of
elementwise adds (``_tree_mean``) instead of a CUDA reduction, whose work split depends
on the batch size: an image's result is the same whatever batch it is in, and agrees
with scikit-image to ~1e-7 relative (PSNR ~1e-15). Inputs are float32 RGB in [0, 1],
shaped [N, H, W, 3] on one device; outputs are float64 numpy arrays of length N.
"""

from __future__ import annotations

import math

import numpy as np
import torch

# skimage.color.colorconv.xyz_from_rgb and the D65 / 2-degree reference white.
_XYZ_FROM_RGB = ((0.412453, 0.357580, 0.180423),
                 (0.212671, 0.715160, 0.072169),
                 (0.019334, 0.119193, 0.950227))
_WHITE = (0.95047, 1.0, 1.08883)


def _tree_mean(values: torch.Tensor) -> torch.Tensor:
    """Row means of [N, M] in float64 by a fixed pairwise tree (zero-padded to a power of
    two): only elementwise adds, so the arithmetic of a row never depends on N."""
    x = values.double()
    count = x.shape[1]
    width = 1 << (count - 1).bit_length()
    if width != count:
        x = torch.nn.functional.pad(x, (0, width - count))
    while x.shape[1] > 1:
        x = x[:, 0::2] + x[:, 1::2]
    return x[:, 0] / count


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """skimage.metrics.peak_signal_noise_ratio(target, prediction, data_range=1)."""
    difference = target - prediction  # float32, as skimage on float32 inputs
    mse = _tree_mean((difference * difference).flatten(1)).cpu().numpy()
    with np.errstate(divide="ignore"):
        return np.where(mse == 0, np.inf, 10.0 * np.log10(1.0 / mse))


def _gaussian_valid(image: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """scipy.ndimage.gaussian_filter on [M, H, W] float32, valid region only.

    Rows first, then columns; float64 accumulation, float32 output after each pass,
    as ndimage.correlate1d. Written as a weighted sum of shifted views in a fixed order
    (not a convolution kernel) so every image gets the same arithmetic whatever the
    batch it is in. Only the valid region is computed: SSIM crops exactly the border
    where the boundary mode would matter.
    """
    taps = weights.numel()
    x = image.double()
    height, width = x.shape[-2] - taps + 1, x.shape[-1] - taps + 1
    rows = sum(weights[k] * x[:, k:k + height, :] for k in range(taps)).float().double()
    return sum(weights[k] * rows[:, :, k:k + width] for k in range(taps)).float()


def ssim(prediction: torch.Tensor, target: torch.Tensor, owner: torch.Tensor | None = None,
         sigma: float = 1.5, truncate: float = 3.5, k1: float = 0.01,
         k2: float = 0.03) -> np.ndarray:
    """skimage structural_similarity(target, prediction, data_range=1, channel_axis=-1,
    gaussian_weights=True, sigma=1.5, use_sample_covariance=False, win_size=11).

    ``owner[i]`` names the row of ``target`` that prediction ``i`` is compared with, so
    several predictions of one image share its filtered target maps; without it, row i
    of ``target`` belongs to prediction i.
    """
    radius = int(truncate * sigma + 0.5)
    offsets = torch.arange(-radius, radius + 1, device=prediction.device, dtype=torch.float64)
    weights = torch.exp(-0.5 * offsets ** 2 / sigma ** 2)
    weights = weights / weights.sum()
    n, channels = prediction.shape[0], prediction.shape[-1]
    if owner is None:
        owner = torch.arange(n, device=prediction.device)
    planes = lambda image: image.permute(0, 3, 1, 2).reshape(-1, *image.shape[1:3])  # noqa: E731
    rows = (owner[:, None] * channels + torch.arange(channels, device=owner.device)).flatten()
    im1 = planes(target)  # skimage im1 = target
    im2 = planes(prediction)
    ux = _gaussian_valid(im1, weights).index_select(0, rows)
    uxx = _gaussian_valid(im1 * im1, weights).index_select(0, rows)
    im1 = im1.index_select(0, rows)
    uy = _gaussian_valid(im2, weights)
    uyy = _gaussian_valid(im2 * im2, weights)
    uxy = _gaussian_valid(im1 * im2, weights)
    vx, vy, vxy = uxx - ux * ux, uyy - uy * uy, uxy - ux * uy
    c1, c2 = (k1 * 1.0) ** 2, (k2 * 1.0) ** 2
    a1, a2 = 2 * ux * uy + c1, 2 * vxy + c2
    b1, b2 = ux ** 2 + uy ** 2 + c1, vx + vy + c2
    s = (a1 * a2) / (b1 * b2)
    # Valid region == skimage crop(S, pad); per-channel mean in float64, then channel mean.
    per_channel = _tree_mean(s.flatten(1)).view(n, -1)
    # numpy's mean of the three channel values: ((c0 + c1) + c2) / 3
    return ((per_channel[:, 0] + per_channel[:, 1] + per_channel[:, 2]) / 3).cpu().numpy()


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """skimage.color.rgb2lab(rgb.astype(float64), illuminant='D65', observer='2')."""
    arr = rgb.double()
    linear = torch.where(arr > 0.04045, torch.pow((arr + 0.055) / 1.055, 2.4), arr / 12.92)
    # Explicit 3-term sums in a fixed order instead of a matmul, whose cuBLAS algorithm
    # (and so the rounding) would depend on how many pixels are in the batch.
    r, g, b = linear.unbind(-1)
    xyz = torch.stack([(m0 * r + m1 * g + m2 * b) / white
                       for (m0, m1, m2), white in zip(_XYZ_FROM_RGB, _WHITE)], dim=-1)
    f = torch.where(xyz > 0.008856, torch.sign(xyz) * xyz.abs() ** (1.0 / 3.0),
                    7.787 * xyz + 16.0 / 116.0)
    x, y, z = f.unbind(-1)
    return torch.stack([116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)], dim=-1)


def _polar_2pi(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    theta = torch.atan2(y, x)
    return torch.hypot(x, y), theta + torch.where(theta < 0.0, 2 * math.pi, 0.0)


def ciede2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """skimage.color.deltaE_ciede2000(lab1, lab2, kL=1, kC=1, kH=1), per pixel."""
    L1, a1, b1 = lab1.unbind(-1)
    L2, a2, b2 = lab2.unbind(-1)
    cbar = 0.5 * (torch.hypot(a1, b1) + torch.hypot(a2, b2))
    c7 = cbar ** 7
    g = 0.5 * (1 - torch.sqrt(c7 / (c7 + 25 ** 7)))
    scale = 1 + g
    C1, h1 = _polar_2pi(a1 * scale, b1)
    C2, h2 = _polar_2pi(a2 * scale, b2)
    lbar = 0.5 * (L1 + L2)
    tmp = (lbar - 50) ** 2
    sl = 1 + 0.015 * tmp / torch.sqrt(20 + tmp)
    l_term = (L2 - L1) / sl
    cbar = 0.5 * (C1 + C2)
    sc = 1 + 0.045 * cbar
    c_term = (C2 - C1) / sc
    h_diff, h_sum, cc = h2 - h1, h1 + h2, C1 * C2
    dh = h_diff - torch.where(h_diff > math.pi, 2 * math.pi, 0.0) + torch.where(h_diff < -math.pi, 2 * math.pi, 0.0)
    dh = torch.where(cc == 0.0, 0.0, dh)
    dh_term = 2 * torch.sqrt(cc) * torch.sin(dh / 2)
    mask = (cc != 0.0) & (h_diff.abs() > math.pi)
    hbar = h_sum + torch.where(mask & (h_sum < 2 * math.pi), 2 * math.pi, 0.0) \
        - torch.where(mask & (h_sum >= 2 * math.pi), 2 * math.pi, 0.0)
    hbar = torch.where(cc == 0.0, hbar * 2, hbar) * 0.5
    t = (1 - 0.17 * torch.cos(hbar - math.radians(30)) + 0.24 * torch.cos(2 * hbar)
         + 0.32 * torch.cos(3 * hbar + math.radians(6)) - 0.20 * torch.cos(4 * hbar - math.radians(63)))
    sh = 1 + 0.015 * cbar * t
    h_term = dh_term / sh
    c7 = cbar ** 7
    rc = 2 * torch.sqrt(c7 / (c7 + 25 ** 7))
    dtheta = math.radians(30) * torch.exp(-(((torch.rad2deg(hbar) - 275) / 25) ** 2))
    r_term = -torch.sin(2 * dtheta) * rc * c_term * h_term
    de2 = l_term ** 2 + c_term ** 2 + h_term ** 2 + r_term
    return torch.sqrt(torch.clamp(de2, min=0))


def delta_e00(prediction: torch.Tensor, target_lab: torch.Tensor) -> np.ndarray:
    """Per-image mean CIEDE2000 between predictions [N,H,W,3] and target LAB [N or 1,H,W,3]."""
    return _tree_mean(ciede2000(rgb_to_lab(prediction), target_lab).flatten(1)).cpu().numpy()
