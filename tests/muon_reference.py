"""Frozen per-parameter Muon (pre-foreach) used as the oracle in optimizer tests."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import Tensor
from torch.optim import Optimizer


def _newton_schulz(update: Tensor, steps: int = 5,
                    coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
                    eps: float = 1e-8) -> Tensor:
    """Optax default Frobenius-preconditioned Newton-Schulz iteration."""
    original_dtype = update.dtype
    x = update.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (torch.linalg.vector_norm(x) + eps)
    a, b, c = coefficients
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.to(original_dtype)


def _newton_schulz_cost(parameter: Tensor) -> int:
    rows, cols = sorted(parameter.shape)
    return rows * rows * cols


class ReferenceMuon(Optimizer):
    """Optax-compatible partitioned Muon.

    As in ``optax.contrib.muon``, exactly 2-D parameters use Nesterov Muon;
    biases, norm scales, token tensors, and convolution kernels use
    Nesterov-AdamW.
    PyTorch stores linear kernels transposed relative to Flax, so width scaling
    is computed from ``(fan_in=shape[1], fan_out=shape[0])``.

    With ``distributed=True`` under an initialized process group, each rank runs
    Newton-Schulz for its share of the matrices only (balanced by cost) and the
    finished FP32 updates are all-gathered, so every rank applies bit-identical
    updates. Momentum stays replicated, so checkpoints are unchanged.
    """

    def __init__(self, params, lr: float = 1e-3, beta: float = 0.95,
                 adam_b1: float = 0.9, adam_b2: float = 0.95,
                 eps: float = 1e-8, weight_decay: float = 0.0,
                 adam_weight_decay: float = 0.0, nesterov: bool = True,
                 ns_steps: int = 5, distributed: bool = False):
        defaults = dict(lr=lr, beta=beta, adam_b1=adam_b1, adam_b2=adam_b2,
                        eps=eps, weight_decay=weight_decay,
                        adam_weight_decay=adam_weight_decay,
                        nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)
        self.distributed = distributed
        self._owners: dict[Tensor, int] | None = None

    def _world(self) -> tuple[int, int]:
        if not (self.distributed and dist.is_available() and dist.is_initialized()):
            return 0, 1
        return dist.get_rank(), dist.get_world_size()

    def _matrix_owners(self, world_size: int) -> dict[Tensor, int]:
        """Deterministic greedy assignment of 2-D parameters to ranks by NS cost."""
        if self._owners is None:
            matrices = [parameter for group in self.param_groups
                        for parameter in group["params"] if parameter.ndim == 2]
            loads = [0] * world_size
            owners = {}
            # sorted() is stable, so equal-cost matrices keep parameter order.
            for parameter in sorted(matrices, key=lambda value: -_newton_schulz_cost(value)):
                rank = min(range(world_size), key=loads.__getitem__)
                owners[parameter] = rank
                loads[rank] += _newton_schulz_cost(parameter)
            self._owners = owners
        return self._owners

    @staticmethod
    def _all_gather_updates(pending: list, owners: dict[Tensor, int], rank: int,
                            world_size: int) -> None:
        by_rank = [[index for index, (parameter, _, _) in enumerate(pending)
                    if owners[parameter] == owner] for owner in range(world_size)]
        sizes = [sum(pending[index][0].numel() for index in indices) for indices in by_rank]
        reference = pending[0][0]
        width = max(sizes)
        local = torch.zeros(width, dtype=reference.dtype, device=reference.device)
        if by_rank[rank]:
            torch.cat([pending[index][2].reshape(-1) for index in by_rank[rank]],
                      out=local[:sizes[rank]])
        gathered = torch.empty(world_size * width, dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(gathered, local)
        for owner, indices in enumerate(by_rank):
            offset = owner * width
            for index in indices:
                parameter, group, _ = pending[index]
                pending[index] = (parameter, group,
                                  gathered[offset:offset + parameter.numel()].view_as(parameter))
                offset += parameter.numel()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        rank, world_size = self._world()
        owners = self._matrix_owners(world_size) if world_size > 1 else None
        pending = []  # (matrix, group, scaled Newton-Schulz update or None)
        for group in self.param_groups:
            lr = group["lr"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                state = self.state[parameter]
                state["step"] = state.get("step", 0) + 1
                step = state["step"]
                if parameter.ndim == 2:
                    momentum = state.setdefault("momentum", torch.zeros_like(parameter))
                    beta = group["beta"]
                    momentum.mul_(beta).add_(gradient, alpha=1 - beta)
                    if owners is not None and owners[parameter] != rank:
                        pending.append((parameter, group, None))
                        continue
                    # Matches Optax's bias-corrected Nesterov form.
                    if group["nesterov"]:
                        update = beta * momentum / (1 - beta ** (step + 1))
                        update = update + (1 - beta) * gradient / (1 - beta ** step)
                    else:
                        update = momentum / (1 - beta ** step)
                    update = _newton_schulz(update, group["ns_steps"], eps=group["eps"])
                    fan_out, fan_in = parameter.shape
                    update.mul_(math.sqrt(max(1.0, fan_out / fan_in)))
                    pending.append((parameter, group, update))
                else:
                    b1, b2, eps = group["adam_b1"], group["adam_b2"], group["eps"]
                    first = state.setdefault("exp_avg", torch.zeros_like(parameter))
                    second = state.setdefault("exp_avg_sq", torch.zeros_like(parameter))
                    first.mul_(b1).add_(gradient, alpha=1 - b1)
                    second.mul_(b2).addcmul_(gradient, gradient, value=1 - b2)
                    if group["nesterov"]:
                        first_hat = b1 * first / (1 - b1 ** (step + 1))
                        first_hat = first_hat + (1 - b1) * gradient / (1 - b1 ** step)
                    else:
                        first_hat = first / (1 - b1 ** step)
                    second_hat = second / (1 - b2 ** step)
                    denominator = second_hat.sqrt().add_(eps)
                    if group["adam_weight_decay"]:
                        parameter.mul_(1 - lr * group["adam_weight_decay"])
                    parameter.addcdiv_(first_hat, denominator, value=-lr)
        if owners is not None and pending:
            self._all_gather_updates(pending, owners, rank, world_size)
        for parameter, group, update in pending:
            if group["weight_decay"]:
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
            parameter.add_(update, alpha=-group["lr"])
        return loss
