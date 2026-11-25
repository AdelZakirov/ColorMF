"""Official Pixel Mean Flow training objective with fixed-L conditioning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class MeanFlowTerms:
    z: Tensor
    r: Tensor
    t: Tensor
    u_prediction: Tensor
    velocity_prediction: Tensor
    jvp_direction: Tensor
    velocity_target: Tensor
    average_velocity_jvp: Tensor
    corrected_velocity: Tensor
    reconstructed_ab: Tensor
    main_loss: Tensor
    auxiliary_loss: Tensor
    perceptual_lpips_loss: Tensor
    perceptual_convnext_loss: Tensor
    chroma_edge_loss: Tensor
    chroma_edge_loss_per_example: Tensor
    total_loss: Tensor
    main_loss_per_example: Tensor
    auxiliary_loss_per_example: Tensor
    total_loss_per_example: Tensor
    main_velocity_mse_per_example: Tensor
    auxiliary_velocity_mse_per_example: Tensor
    repa_loss: Optional[Tensor] = None

    @property
    def average_velocity(self) -> Tensor:
        return self.u_prediction


def sample_rt(batch_size: int, device: torch.device, *, dtype: torch.dtype = torch.float32,
              generator: Optional[torch.Generator] = None, p_mean: float = 0.8,
              p_std: float = 0.8, data_proportion: float = 0.5,
              tr_uniform: bool = False, uniform_probability: float = 0.1) -> Tuple[Tensor, Tensor]:
    if not 0.0 <= data_proportion <= 1.0:
        raise ValueError("data_proportion must be in [0,1]")
    if p_std <= 0 or not 0.0 <= uniform_probability <= 1.0:
        raise ValueError("invalid time-distribution parameters")
    t = torch.sigmoid(p_mean + p_std * torch.randn(
        batch_size, device=device, dtype=dtype, generator=generator))
    r = torch.sigmoid(p_mean + p_std * torch.randn(
        batch_size, device=device, dtype=dtype, generator=generator))
    if tr_uniform:
        mask = torch.rand(batch_size, device=device, generator=generator) < uniform_probability
        t = torch.where(mask, torch.rand(batch_size, device=device, dtype=dtype,
                                         generator=generator), t)
        r = torch.where(mask, torch.rand(batch_size, device=device, dtype=dtype,
                                         generator=generator), r)
    diagonal = int(batch_size * data_proportion)
    if diagonal:
        r = r.clone()
        r[:diagonal] = t[:diagonal]
    return torch.minimum(r, t), torch.maximum(r, t)


def interpolate(x: Tensor, noise: Tensor, t: Tensor) -> Tensor:
    return torch.lerp(x, noise, t.reshape(-1, *([1] * (x.ndim - 1))))


def _clip_time(t: Tensor) -> Tensor:
    value = t.float()
    # minimum/maximum preserves the JAX clip boundary's half derivative.
    return torch.minimum(torch.maximum(value, value.new_tensor(0.05)),
                         value.new_tensor(1.0))


def stabilized_velocity_target(x: Tensor, noise: Tensor, z: Tensor, t: Tensor) -> Tensor:
    del noise
    return (z.float() - x.float()) / _clip_time(t).reshape(-1, *([1] * (x.ndim - 1)))


def average_velocity(z: Tensor, clean_prediction: Tensor, t: Tensor) -> Tensor:
    """Clean endpoint to average velocity conversion used by pMF heads."""
    return (z.float() - clean_prediction.float()) / _clip_time(t).reshape(
        -1, *([1] * (z.ndim - 1)))


JvpCall = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]


def make_jvp_call(forward: Callable) -> JvpCall:
    """(u, du/dt, v) of forward(z, L, r, t) along (direction, 1, 0).

    Wrap the returned call in torch.compile as a whole: a compiled forward alone
    graph-breaks back to eager inside torch.func.jvp. A pMF network runs its manual
    attention here (fused attention has no forward-mode AD).
    """
    owner = getattr(forward, "__self__", forward)
    manual = {"sdpa": False} if hasattr(owner, "sdpa_attention") else {}

    def jvp_call(z: Tensor, L: Tensor, r: Tensor, t: Tensor, direction: Tensor,
                 return_velocity: bool = True, **condition):
        # ``condition``: optional CFG inputs (omega, keep_condition), closed over like L.
        # ``return_velocity=False``: v is None (the v head is skipped), for the split JVP.
        primals, tangents = (z, t, r), (direction, torch.ones_like(t), torch.zeros_like(r))
        if not return_velocity:
            def u_only(z_value: Tensor, t_value: Tensor, r_value: Tensor):
                return forward(z_value, L, r_value, t_value, return_velocity=False,
                               **manual, **condition)[0]

            return (*torch.func.jvp(u_only, primals, tangents), None)

        def u_with_aux(z_value: Tensor, t_value: Tensor, r_value: Tensor):
            return forward(z_value, L, r_value, t_value, **manual, **condition)

        return torch.func.jvp(u_with_aux, primals, tangents, has_aux=True)
    return jvp_call


def jvp_average_velocity(model: Callable, z: Tensor, L: Tensor, r: Tensor, t: Tensor,
                         velocity_direction: Tensor) -> Tensor:
    """JVP of u(z,t,r) along (stop_grad(v_dir), 1, 0), with L closed over."""
    def u_fn(z_value: Tensor, t_value: Tensor, r_value: Tensor) -> Tensor:
        return model(z_value, L, r_value, t_value)[0]

    _, tangent = torch.func.jvp(
        u_fn, (z, t, r),
        (velocity_direction.detach(), torch.ones_like(t), torch.zeros_like(r)))
    return tangent


def _adaptive_loss(residual: Tensor, norm_p: float, norm_eps: float):
    squared = residual.float().pow(2).flatten(1)
    summed = squared.sum(dim=1)
    normalized = summed / (summed + norm_eps).pow(norm_p).detach()
    return normalized.mean(), normalized, squared.mean(dim=1)


def _adaptive_values(values: Tensor, norm_p: float, norm_eps: float) -> Tensor:
    return values.float() / (values.float() + norm_eps).pow(norm_p).detach()


def _validate_edge_loss_parameters(
    edge_loss_weight: float,
    edge_boundary_boost: float,
    edge_tau: float,
    edge_max_t: float,
) -> tuple[float, float, float, float]:
    try:
        weight = float(edge_loss_weight)
        boundary_boost = float(edge_boundary_boost)
        tau = float(edge_tau)
        max_t = float(edge_max_t)
    except (TypeError, ValueError) as error:
        raise ValueError("edge loss parameters must be finite numbers") from error
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("edge_loss_weight must be finite and non-negative")
    if not math.isfinite(boundary_boost) or boundary_boost < 0.0:
        raise ValueError("edge_boundary_boost must be finite and non-negative")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("edge_tau must be finite and positive")
    if not math.isfinite(max_t) or not 0.0 <= max_t <= 1.0:
        raise ValueError("edge_max_t must be finite and within [0, 1]")
    return weight, boundary_boost, tau, max_t


_SOBEL_KERNELS: dict[tuple[torch.device, torch.dtype], Tensor] = {}


def _sobel_kernels(reference: Tensor) -> Tensor:
    """Cached per device: building them from a Python list every call is a
    pageable host-to-device copy, which waits for the whole GPU queue."""
    key = (reference.device, reference.dtype)
    if key not in _SOBEL_KERNELS:
        _SOBEL_KERNELS[key] = reference.new_tensor(
            [
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            ]
        ).unsqueeze(1) / 8.0
    return _SOBEL_KERNELS[key]


def _chroma_edge_map(ab: Tensor, tau: float) -> Tensor:
    kernels = _sobel_kernels(ab)
    padded = F.pad(ab, (1, 1, 1, 1), mode="replicate")
    dx = F.conv2d(padded, kernels[0:1].expand(2, -1, -1, -1), groups=2)
    dy = F.conv2d(padded, kernels[1:2].expand(2, -1, -1, -1), groups=2)
    magnitude = torch.sqrt(
        dx.square().sum(dim=1, keepdim=True)
        + dy.square().sum(dim=1, keepdim=True)
        + torch.finfo(ab.dtype).eps
    )
    return magnitude / (magnitude + tau)


def _chroma_edge_loss(
    predicted_clean_ab: Tensor,
    target_ab: Tensor,
    t: Tensor,
    *,
    enabled: bool,
    boundary_boost: float,
    tau: float,
    max_t: float,
) -> tuple[Tensor, Tensor]:
    """Return per-example weighted L1 distances between soft chroma edges."""
    zero_per_example = torch.zeros(
        predicted_clean_ab.shape[0],
        device=predicted_clean_ab.device,
        dtype=torch.float32,
    )
    if not enabled:
        return zero_per_example.sum(), zero_per_example
    if predicted_clean_ab.shape[-2] < 2 or predicted_clean_ab.shape[-1] < 2:
        raise ValueError("edge loss requires spatial dimensions of at least 2x2")

    if max_t >= 1.0:
        # t never exceeds 1, so every example is active; skip nonzero(), which
        # blocks the CPU until the GPU catches up.
        active_indices = None
        predicted_ab = predicted_clean_ab.float()
        target_ab = target_ab.float()
    else:
        active = t.flatten() <= max_t
        active_indices = active.nonzero(as_tuple=True)[0]
        if not active_indices.numel():
            return predicted_clean_ab.float().sum() * 0.0, zero_per_example
        predicted_ab = predicted_clean_ab[active_indices].float()
        target_ab = target_ab[active_indices].float()
    predicted_edges = _chroma_edge_map(predicted_ab, tau)
    target_edges = _chroma_edge_map(target_ab, tau)
    weights = (1.0 + boundary_boost * target_edges).detach()
    active_values = (
        (weights * torch.abs(predicted_edges - target_edges)).flatten(1).sum(1)
        / weights.flatten(1).sum(1)
    )
    if active_indices is None:
        return active_values.mean(), active_values
    per_example = zero_per_example.index_copy(0, active_indices, active_values)
    return active_values.mean(), per_example


def _auxiliary_direction(model: Callable, z: Tensor, L: Tensor, t: Tensor,
                         **condition) -> Tensor:
    direction_fn = getattr(model, "auxiliary_direction", None)
    if direction_fn is None:
        return model(z, L, t, t, **condition)[1]
    return direction_fn(z, L, t, **condition)


def sample_guidance_scale(batch_size: int, device: torch.device, max_scale: float,
                          generator: Optional[torch.Generator] = None) -> Tensor:
    """pMF's CFG scale sampler (cfg_beta = 1): omega = (1 + max_scale) ** u, u ~ U(0, 1)."""
    u = torch.rand(batch_size, device=device, generator=generator)
    return torch.exp(u * math.log1p(max_scale))


def random_patch_keep(batch_size: int, tokens: int, low: float, high: float, device: torch.device,
                      generator: Optional[torch.Generator] = None) -> Tensor:
    """[B, N] keep mask: each example hides a fraction ~ U(low, high) of its L patches (MAE-style)."""
    ratio = low + (high - low) * torch.rand(batch_size, 1, device=device, generator=generator)
    return torch.rand(batch_size, tokens, device=device, generator=generator) >= ratio


def condition_keep(batch_size: int, dropout: float, device: torch.device,
                   generator: Optional[torch.Generator] = None,
                   diagonal_count: Optional[int] = None) -> Tensor:
    """[B] mask of rows that keep the condition. With ``diagonal_count`` (pMF's cond_drop) the
    Binomial(B, dropout) dropped rows are always the first ones, i.e. the r == t rows."""
    drawn = torch.rand(batch_size, device=device, generator=generator) < dropout
    if diagonal_count is None:
        return ~drawn
    count = torch.clamp(drawn.sum(), max=diagonal_count)
    return torch.arange(batch_size, device=device) >= count


def project_guidance(direction: Tensor, reference: Tensor, eta: float) -> Tensor:
    """APG split of a guidance term: keep the part orthogonal to ``reference`` and eta
    times the parallel part (per example, over all pixels)."""
    flat = reference.float().flatten(1)
    unit = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    d = direction.float().flatten(1)
    parallel = (d * unit).sum(1, keepdim=True) * unit
    return (d - parallel + eta * parallel).view_as(direction)


def _split_diagonal_predictions(
    model: Callable, z: Tensor, L: Tensor, r: Tensor, t: Tensor, jvp_call: JvpCall,
    condition: Optional[dict] = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    condition = condition or {}
    diagonal = torch.eq(r, t)
    diagonal_indices = diagonal.nonzero(as_tuple=True)[0]
    off_diagonal_indices = (~diagonal).nonzero(as_tuple=True)[0]

    u_prediction = torch.zeros_like(z)
    velocity_prediction = torch.zeros_like(z)
    jvp_direction = torch.zeros_like(z)
    average_velocity_jvp = torch.zeros_like(z)

    if diagonal_indices.numel():
        u_diagonal, v_diagonal = model(
            z[diagonal_indices],
            L[diagonal_indices],
            r[diagonal_indices],
            t[diagonal_indices],
            **{name: value[diagonal_indices] for name, value in condition.items()},
        )
        u_prediction = u_prediction.index_copy(0, diagonal_indices, u_diagonal)
        velocity_prediction = velocity_prediction.index_copy(
            0, diagonal_indices, v_diagonal
        )
        jvp_direction = jvp_direction.index_copy(
            0, diagonal_indices, v_diagonal.detach()
        )

    if off_diagonal_indices.numel():
        z_off = z[off_diagonal_indices]
        L_off = L[off_diagonal_indices]
        r_off = r[off_diagonal_indices]
        t_off = t[off_diagonal_indices]
        condition_off = {name: value[off_diagonal_indices] for name, value in condition.items()}
        with torch.no_grad():
            direction_off = _auxiliary_direction(model, z_off, L_off, t_off, **condition_off)

        u_off, jvp_off, v_off = jvp_call(
            z_off, L_off, r_off, t_off, direction_off.detach(), **condition_off
        )
        u_prediction = u_prediction.index_copy(0, off_diagonal_indices, u_off)
        velocity_prediction = velocity_prediction.index_copy(
            0, off_diagonal_indices, v_off
        )
        jvp_direction = jvp_direction.index_copy(
            0, off_diagonal_indices, direction_off
        )
        average_velocity_jvp = average_velocity_jvp.index_copy(
            0, off_diagonal_indices, jvp_off
        )

    return (
        u_prediction,
        average_velocity_jvp,
        velocity_prediction,
        jvp_direction,
    )


def _leading_diagonal_predictions(
    model: Callable, z: Tensor, L: Tensor, r: Tensor, t: Tensor, jvp_call: JvpCall,
    diagonal_count: int, hidden_after: Optional[int] = None,
    condition: Optional[dict] = None, direction_condition: Optional[dict] = None,
    split_jvp: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    """``_split_diagonal_predictions`` when the first ``diagonal_count`` rows are r == t.

    ``sample_rt`` lays batches out that way, so slicing replaces the
    ``nonzero()`` index lookups, each of which blocks the CPU on the GPU queue.

    ``split_jvp``: du/dt enters the loss only through the stop-gradient target, so the
    JVP of the r != t rows runs without autograd, and u, v of the whole batch come from
    one plain forward with gradients (which may use fused attention). Same loss and
    gradients; no backward through the tangent and no tangent activations kept.
    """
    k = diagonal_count
    condition = condition or {}
    head = {name: value[:k] for name, value in condition.items()}
    tail = {name: value[k:].clone() for name, value in condition.items()}
    # The JVP tangent (instantaneous velocity) may use other conditioning than u, as in
    # pMF with a guidance interval: effective omega and the full interval [0, 1].
    direction_tail = tail if direction_condition is None else {
        name: value[k:].clone() for name, value in direction_condition.items()}
    hidden = None
    if split_jvp:
        z_off, L_off, r_off, t_off = (value[k:].clone() for value in (z, L, r, t))
        with torch.no_grad():
            direction_off = _auxiliary_direction(model, z_off, L_off, t_off, **direction_tail)
            _, jvp_off, _ = jvp_call(z_off, L_off, r_off, t_off, direction_off,
                                     return_velocity=False, **tail)
        if hidden_after is None:
            u, v = model(z, L, r, t, **condition)
        else:
            u, v, hidden = model(z, L, r, t, hidden_after=hidden_after, **condition)
        return (
            u,
            torch.cat([jvp_off.new_zeros((k, *jvp_off.shape[1:])), jvp_off]),
            v,
            torch.cat([v[:k].detach(), direction_off]),
            hidden,
        )
    if hidden_after is None:
        u_diagonal, v_diagonal = model(z[:k], L[:k], r[:k], t[:k], **head)
    else:
        u_diagonal, v_diagonal, hidden = model(z[:k], L[:k], r[:k], t[:k],
                                               hidden_after=hidden_after, **head)
    # Fresh tensors, as index gathers produced: a sliced view's storage offset turns
    # symbolic once torch.compile goes dynamic, which forward-mode AD cannot handle.
    z_off, L_off, r_off, t_off = (value[k:].clone() for value in (z, L, r, t))
    with torch.no_grad():
        direction_off = _auxiliary_direction(model, z_off, L_off, t_off, **direction_tail)
    u_off, jvp_off, v_off = jvp_call(z_off, L_off, r_off, t_off, direction_off.detach(), **tail)
    return (
        torch.cat([u_diagonal, u_off]),
        torch.cat([jvp_off.new_zeros((k, *jvp_off.shape[1:])), jvp_off]),
        torch.cat([v_diagonal, v_off]),
        torch.cat([v_diagonal.detach(), direction_off]),
        hidden,
    )


def meanflow_terms(model: Callable, x: Tensor, L: Tensor, *, noise: Optional[Tensor] = None,
                   r: Optional[Tensor] = None, t: Optional[Tensor] = None,
                   generator: Optional[torch.Generator] = None, auxiliary_weight: float = 1.0,
                   noise_scale: float = 1.0,
                   adaptive_power: float = 1.0, adaptive_epsilon: float = 0.01,
                   p_mean: float = 0.8, p_std: float = 0.8, data_proportion: float = 0.5,
                   tr_uniform: bool = False, uniform_probability: float = 0.1,
                   perceptual_fn: Optional[Callable[..., tuple[Tensor, Tensor]]] = None,
                   lpips_weight: float = 0.0, convnext_weight: float = 0.0,
                   perceptual_max_t: float = 0.8,
                   perceptual_capacity: Optional[float] = None,
                   repa_fn: Optional[Callable[[Tensor, Tensor, Tensor], Tensor]] = None,
                   repa_weight: float = 0.0, repa_depth: Optional[int] = None,
                   cfg_max_scale: Optional[float] = None, cfg_dropout: float = 0.1,
                   cfg_mode: str = "null", cfg_mask_ratio: tuple[float, float] = (0.25, 0.75),
                   cfg_apg_eta: Optional[float] = None, cfg_interval: bool = False,
                   cfg_drop_diagonal: bool = False,
                   semantic: Optional[Tensor] = None,
                   split_diagonal_jvp: bool = False,
                   edge_loss_enabled: bool = False,
                   edge_loss_weight: float = 0.02,
                   edge_boundary_boost: float = 4.0,
                   edge_tau: float = 0.1,
                   edge_max_t: float = 1.0,
                   regression: bool = False,
                   split_jvp: bool = False,
                   jvp_call: Optional[JvpCall] = None) -> MeanFlowTerms:
    """Evaluate official pMF training math for stochastic chroma state only.

    ``jvp_call`` defaults to ``make_jvp_call(model)``; pass a torch.compile'd one
    built from the eager forward to compile the JVP.

    Perceptual losses count only for ``t < perceptual_max_t`` but always run on a
    fixed number of examples (no host sync, static shapes): the whole batch, or
    ``ceil(perceptual_capacity * B)`` with eligible examples first. Eligible
    examples beyond that capacity get no perceptual loss.

    ``regression``: the deterministic control with the same network and losses. Noise is zero,
    r = 0 and t = 1 for every example (so z = 0 and the target is the colorization itself), one
    plain forward without JVP or guidance, and the perceptual and edge losses act on every example.

    ``split_jvp``: the JVP without autograd plus one plain forward with gradients
    (``_leading_diagonal_predictions``); same loss and gradients, faster and lighter.
    """
    if x.ndim != 4 or x.shape[1] != 2:
        raise ValueError("x must be stochastic ab state [B,2,H,W]")
    if L.shape != (x.shape[0], 1, *x.shape[-2:]):
        raise ValueError("L must be fixed [B,1,H,W]")
    edge_loss_weight, edge_boundary_boost, edge_tau, edge_max_t = _validate_edge_loss_parameters(
        edge_loss_weight, edge_boundary_boost, edge_tau, edge_max_t
    )
    if not math.isfinite(float(noise_scale)) or noise_scale <= 0:
        raise ValueError("noise_scale must be a finite positive number")
    if regression:
        if cfg_max_scale is not None or (repa_fn is not None and repa_weight > 0):
            raise ValueError("regression has no guidance and no REPA")
        noise = torch.zeros_like(x)
        r = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        t = torch.ones_like(r)
    if noise is None:
        noise = noise_scale * torch.randn(
            x.shape, device=x.device, dtype=x.dtype, generator=generator
        )
    # When both times are sampled here, sample_rt puts the r == t rows first.
    diagonal_count = int(x.shape[0] * data_proportion) if r is None and t is None else None
    if r is None or t is None:
        sampled_r, sampled_t = sample_rt(
            x.shape[0], x.device, dtype=x.dtype, generator=generator, p_mean=p_mean,
            p_std=p_std, data_proportion=data_proportion, tr_uniform=tr_uniform,
            uniform_probability=uniform_probability)
        r = sampled_r if r is None else r
        t = sampled_t if t is None else t

    z = interpolate(x, noise, t)
    target = stabilized_velocity_target(x, noise, z, t).detach()
    if jvp_call is None:
        jvp_call = make_jvp_call(model)

    if split_diagonal_jvp and diagonal_count is not None:
        all_diagonal = diagonal_count == x.shape[0]
        some_diagonal = 0 < diagonal_count < x.shape[0]
    elif split_diagonal_jvp:
        all_diagonal = bool(torch.all(torch.eq(r, t)))
        some_diagonal = not all_diagonal and bool(torch.any(torch.eq(r, t)))
    else:
        all_diagonal = some_diagonal = False
    use_repa = repa_fn is not None and repa_weight > 0
    use_cfg = cfg_max_scale is not None
    if use_repa and not (some_diagonal and diagonal_count is not None):
        raise ValueError("REPA needs the leading-diagonal path (split_diagonal_jvp with "
                         "internally sampled r, t and 0 < data_proportion < 1)")
    # CFG also allows data_proportion = 1 (every row r = t): plain flow matching with the same
    # network, losses and guidance, the multi-step baseline of the paper.
    if use_cfg and not ((some_diagonal or all_diagonal) and diagonal_count is not None):
        raise ValueError("CFG needs the leading-diagonal path (split_diagonal_jvp with "
                         "internally sampled r, t and 0 < data_proportion <= 1)")
    condition = {}
    if use_cfg:
        # pMF-style CFG folded into the target: per-example omega in [1, 1 + max], and a
        # cfg_dropout share of examples trained without L (null condition, plain target).
        omega = sample_guidance_scale(x.shape[0], x.device, cfg_max_scale, generator)
        keep = condition_keep(x.shape[0], cfg_dropout, x.device, generator,
                              diagonal_count if cfg_drop_diagonal else None)
        condition = {"omega": omega.to(x.dtype), "keep_condition": keep}
        if cfg_mode == "mask":
            # Masked-L CFG: the cfg_dropout share sees L with a random fraction of its patches
            # replaced by the null token (and learns to colour them from context); the rest
            # train towards the target guided away from a masked-L prediction.
            patch_keep = random_patch_keep(x.shape[0], model.num_spatial_tokens, *cfg_mask_ratio,
                                           x.device, generator)
            full = torch.ones_like(patch_keep)
            condition["keep_condition"] = torch.where(keep[:, None], full, patch_keep)
            # Mask of the weak (guidance) branch: a fresh random mask for the guided rows; the
            # dropped rows reuse their input mask (their target is not guided).
            weak_mask_keep = torch.where(
                keep[:, None], random_patch_keep(x.shape[0], model.num_spatial_tokens,
                                                 *cfg_mask_ratio, x.device, generator), patch_keep)
        elif cfg_mode != "null":
            raise ValueError("cfg_mode must be 'null' or 'mask'")
    direction_condition = None
    if use_cfg and cfg_interval:
        # pMF guidance interval: t_min ~ U(0, 0.5), t_max ~ U(0.5, 1) as network inputs; the
        # target is guided only for t inside it ([0, 1] for the r == t rows). The tangent /
        # conditional velocity uses the effective omega and the full interval, as in pMF.
        t_min = 0.5 * torch.rand(x.shape[0], device=x.device, generator=generator)
        t_max = 0.5 + 0.5 * torch.rand(x.shape[0], device=x.device, generator=generator)
        if diagonal_count:
            rows = torch.arange(x.shape[0], device=x.device) < diagonal_count
            t_min = torch.where(rows, 0.0, t_min)
            t_max = torch.where(rows, 1.0, t_max)
        t_flat = t.reshape(-1).float()
        inside = (t_flat >= t_min) & (t_flat <= t_max)
        omega_eff = torch.where(inside, condition["omega"].float(), 1.0).to(x.dtype)
        condition["t_min"], condition["t_max"] = t_min.to(x.dtype), t_max.to(x.dtype)
        direction_condition = {**condition, "omega": omega_eff,
                               "t_min": torch.zeros_like(condition["t_min"]),
                               "t_max": torch.ones_like(condition["t_max"])}
    weak_semantic = semantic
    if semantic is not None:
        # Frozen-encoder tokens of the gray image: a fixed input like L (zero JVP tangent).
        condition["semantic"] = semantic
        if use_cfg and cfg_mode == "mask":
            # The encoder sees the same patches hidden as the L tokens (its own mask token,
            # before attention, so nothing leaks through global attention): one extra encoder
            # pass gives the weak branch and the dropped rows their masked features.
            weak_semantic = model.semantic_features(L, masked=~weak_mask_keep)
            condition["semantic"] = torch.where(keep[:, None, None], semantic, weak_semantic)
        if direction_condition is not None:
            direction_condition["semantic"] = condition["semantic"]
    hidden = None
    if regression:
        u, v = model(z, L, r, t, **condition)
        v_direction = v.detach()
        jvp = torch.zeros_like(u)
    elif some_diagonal and diagonal_count is not None:
        u, jvp, v, v_direction, hidden = _leading_diagonal_predictions(
            model, z, L, r, t, jvp_call, diagonal_count,
            hidden_after=repa_depth if use_repa else None, condition=condition,
            direction_condition=direction_condition, split_jvp=split_jvp)
    elif some_diagonal:
        if split_jvp:
            raise ValueError("split_jvp needs internally sampled r, t (leading-diagonal path)")
        u, jvp, v, v_direction = _split_diagonal_predictions(model, z, L, r, t, jvp_call,
                                                             condition=condition)
    elif all_diagonal:
        u, v = model(z, L, r, t, **condition)
        v_direction = v.detach()
        jvp = torch.zeros_like(u)
    else:
        with torch.no_grad():
            v_direction = _auxiliary_direction(model, z, L, t, **condition)
        if v_direction is None:
            raise RuntimeError("training requires the deep v branch")

        if split_jvp:
            with torch.no_grad():
                _, jvp, _ = jvp_call(z, L, r, t, v_direction, return_velocity=False, **condition)
            u, v = model(z, L, r, t, **condition)
        else:
            u, jvp, v = jvp_call(z, L, r, t, v_direction.detach(), **condition)
    if use_cfg:
        # v_g = v_t + (1 - 1/omega)(v_c - v_u): v_c is the conditional instantaneous velocity
        # (the JVP tangent, already computed), v_u the null-condition one; no gradients.
        with torch.no_grad():
            if cfg_mode == "mask":
                weak_keep = weak_mask_keep
                guided_rows = keep
            else:
                weak_keep = torch.zeros_like(condition["keep_condition"])
                guided_rows = condition["keep_condition"]
            if direction_condition is not None:
                # pMF: the unconditional / weak velocity at omega = 1, full interval.
                weak = {**direction_condition, "keep_condition": weak_keep,
                        "omega": torch.ones_like(condition["omega"])}
                guidance_omega = direction_condition["omega"]
            else:
                weak = {**condition, "keep_condition": weak_keep}
                guidance_omega = condition["omega"]
            if cfg_mode == "mask" and weak_semantic is not None:
                weak["semantic"] = weak_semantic
            v_weak = _auxiliary_direction(model, z, L, t, **weak)
            scale = (1.0 - 1.0 / guidance_omega.float()).reshape(-1, 1, 1, 1)
            delta = v_direction.float() - v_weak.float()
            if cfg_apg_eta is not None:
                # APG inside the target: drop (eta = 0) the part of the guidance step that is
                # parallel to the conditional clean prediction, i.e. pure saturation.
                clean = z.float() - t.float().reshape(-1, 1, 1, 1) * v_direction.float()
                delta = project_guidance(delta, clean, cfg_apg_eta)
            guided = target.float() + scale * delta
            target = torch.where(guided_rows.reshape(-1, 1, 1, 1),
                                 guided, target.float()).to(target.dtype).detach()
    corrected = u + (t.float() - r.float()).reshape(-1, 1, 1, 1) * jvp.detach()
    loss_u, loss_u_examples, mse_u = _adaptive_loss(
        corrected - target, adaptive_power, adaptive_epsilon)
    loss_v, loss_v_examples, mse_v = _adaptive_loss(
        v - target, adaptive_power, adaptive_epsilon)

    reconstructed_ab = z - t.reshape(-1, 1, 1, 1) * u
    zeros = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
    chroma_edge_loss, chroma_edge_loss_per_example = _chroma_edge_loss(
        reconstructed_ab,
        x,
        t,
        enabled=edge_loss_enabled,
        boundary_boost=edge_boundary_boost,
        tau=edge_tau,
        max_t=edge_max_t,
    )
    lpips_examples = convnext_examples = zeros
    perceptual_examples = zeros
    if perceptual_fn is not None and (lpips_weight or convnext_weight):
        active = torch.ones_like(t.flatten(), dtype=torch.bool) if regression else (
            t.flatten() < perceptual_max_t)
        if perceptual_capacity is None:
            lpips_raw, convnext_raw = perceptual_fn(reconstructed_ab, x, L, generator=generator)
            lpips_examples = torch.where(active, lpips_raw.float(), 0.0)
            convnext_examples = torch.where(active, convnext_raw.float(), 0.0)
        else:
            count = min(x.shape[0], max(1, math.ceil(perceptual_capacity * x.shape[0])))
            order = torch.argsort((~active).to(torch.uint8), stable=True)[:count]
            lpips_raw, convnext_raw = perceptual_fn(
                reconstructed_ab[order], x[order], L[order], generator=generator)
            keep = active[order]
            lpips_examples = zeros.scatter(0, order, torch.where(keep, lpips_raw.float(), 0.0))
            convnext_examples = zeros.scatter(
                0, order, torch.where(keep, convnext_raw.float(), 0.0))
        perceptual_examples = (
            lpips_weight * _adaptive_values(lpips_examples, adaptive_power, adaptive_epsilon)
            + convnext_weight * _adaptive_values(convnext_examples, adaptive_power, adaptive_epsilon))

    repa_loss = None
    repa_examples = zeros
    if use_repa:
        # Diagonal rows (r = t) carry the alignment; scaled so that its batch mean
        # equals the mean over aligned rows.
        k = diagonal_count
        aligned = repa_fn(hidden, x[:k], L[:k]).float()
        repa_loss = aligned.mean()
        repa_examples = torch.cat([aligned * (x.shape[0] / k), zeros[k:]])
    total_examples = (
        loss_u_examples
        + auxiliary_weight * loss_v_examples
        + perceptual_examples
        + edge_loss_weight * chroma_edge_loss_per_example
        + repa_weight * repa_examples
    )
    return MeanFlowTerms(
        z=z, r=r, t=t, u_prediction=u, velocity_prediction=v,
        jvp_direction=v_direction, velocity_target=target, average_velocity_jvp=jvp,
        corrected_velocity=corrected, reconstructed_ab=reconstructed_ab,
        main_loss=loss_u, auxiliary_loss=loss_v,
        perceptual_lpips_loss=lpips_examples.mean(),
        perceptual_convnext_loss=convnext_examples.mean(),
        chroma_edge_loss=chroma_edge_loss,
        chroma_edge_loss_per_example=chroma_edge_loss_per_example,
        total_loss=total_examples.mean(), main_loss_per_example=loss_u_examples,
        auxiliary_loss_per_example=loss_v_examples, total_loss_per_example=total_examples,
        main_velocity_mse_per_example=mse_u, auxiliary_velocity_mse_per_example=mse_v,
        repa_loss=repa_loss)
