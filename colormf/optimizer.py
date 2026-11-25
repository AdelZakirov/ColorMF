"""PyTorch port of the Optax Muon recipe used by official pMF-B."""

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


def _newton_schulz_batched(update: Tensor, steps: int = 5,
                            coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
                            eps: float = 1e-8, dtype: torch.dtype = torch.float32) -> Tensor:
    """``_newton_schulz`` over a [batch, rows, cols] stack with rows <= cols.

    ``dtype=torch.bfloat16`` runs the iteration on bf16 tensor cores as reference
    Muon does (~1.8x faster; ~1.7e-2 relative error vs fp64, against 2.6e-3 for
    TF32, well inside the iteration's own deviation from orthogonality).
    """
    x = update.float()
    x = (x / (torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) + eps)).to(dtype)
    a, b, c = coefficients
    for _ in range(steps):
        gram = x @ x.mT
        # b*gram + c*gram@gram and a*x + (...)@x as GEMM epilogues: no separate
        # elementwise passes over the stacked matrices (as in reference Muon).
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, polynomial, x, beta=a)
    return x.to(update.dtype)


def _orthogonalize(updates: list[Tensor], steps: int, eps: float,
                   dtype: torch.dtype = torch.float32) -> list[Tensor]:
    """Newton-Schulz for many matrices: one batched chain per (short, long) shape.

    Tall matrices are transposed so that W and W.T shapes share a batch, exactly
    as ``_newton_schulz`` orthogonalizes the wide orientation.
    """
    groups: dict[tuple[int, int], list[int]] = {}
    for index, update in enumerate(updates):
        groups.setdefault(tuple(sorted(update.shape)), []).append(index)
    results: list[Tensor | None] = [None] * len(updates)
    for indices in groups.values():
        stack = torch.stack([updates[index].mT if updates[index].shape[0] > updates[index].shape[1]
                             else updates[index] for index in indices])
        for index, result in zip(indices, _newton_schulz_batched(stack, steps, eps=eps, dtype=dtype).unbind(0)):
            results[index] = result.mT if updates[index].shape[0] > updates[index].shape[1] else result
    return results


def _newton_schulz_cost(parameter: Tensor) -> int:
    rows, cols = sorted(parameter.shape)
    return rows * rows * cols


class Muon(Optimizer):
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
                 ns_steps: int = 5, distributed: bool = False,
                 ns_dtype: torch.dtype = torch.float32):
        defaults = dict(lr=lr, beta=beta, adam_b1=adam_b1, adam_b2=adam_b2,
                        eps=eps, weight_decay=weight_decay,
                        adam_weight_decay=adam_weight_decay,
                        nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)
        self.distributed = distributed
        self.ns_dtype = ns_dtype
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
    def _start_all_gather(pending: list, owners: dict[Tensor, int], rank: int,
                          world_size: int):
        """Launch the all-gather of finished updates; ``_finish_all_gather`` waits on it."""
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
        work = dist.all_gather_into_tensor(gathered, local, async_op=True)
        return work, gathered, by_rank, width

    @staticmethod
    def _finish_all_gather(pending: list, handle) -> None:
        work, gathered, by_rank, width = handle
        work.wait()
        for owner, indices in enumerate(by_rank):
            offset = owner * width
            for index in indices:
                parameter, group, _ = pending[index]
                pending[index] = (parameter, group,
                                  gathered[offset:offset + parameter.numel()].view_as(parameter))
                offset += parameter.numel()

    @torch.no_grad()
    def step(self, closure=None):
        """Same math as the per-parameter Optax port, with foreach kernels.

        Elementwise updates use ``torch._foreach_*`` in the original operation
        order; Newton-Schulz is batched per matrix shape. On H200 the former
        per-parameter loop was thousands of tiny kernel launches per step.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        rank, world_size = self._world()
        owners = self._matrix_owners(world_size) if world_size > 1 else None
        pending = []  # (matrix, group, scaled Newton-Schulz update or None)
        adam_work = []  # (group, non-matrix parameters, their steps)
        for group in self.param_groups:
            parameters = [parameter for parameter in group["params"] if parameter.grad is not None]
            if any(parameter.grad.is_sparse for parameter in parameters):
                raise RuntimeError("Muon does not support sparse gradients")
            steps = []
            for parameter in parameters:
                state = self.state[parameter]
                state["step"] = state.get("step", 0) + 1
                steps.append(state["step"])
            matrices = [index for index, parameter in enumerate(parameters) if parameter.ndim == 2]
            others = [index for index, parameter in enumerate(parameters) if parameter.ndim != 2]
            if matrices:
                pending.extend(self._matrix_updates(
                    group, [parameters[i] for i in matrices], [steps[i] for i in matrices],
                    owners, rank))
            if others:
                adam_work.append((group, [parameters[i] for i in others],
                                  [steps[i] for i in others]))
        # The AdamW branch runs while the Newton-Schulz updates are being gathered.
        handle = (self._start_all_gather(pending, owners, rank, world_size)
                  if owners is not None and pending else None)
        for group, parameters, steps in adam_work:
            self._adam_update(group, parameters, steps)
        if handle is not None:
            self._finish_all_gather(pending, handle)
        by_group: dict[int, tuple[dict, list, list]] = {}
        for parameter, group, update in pending:
            entry = by_group.setdefault(id(group), (group, [], []))
            entry[1].append(parameter)
            entry[2].append(update)
        for group, parameters, updates in by_group.values():
            if group["weight_decay"]:
                torch._foreach_mul_(parameters, 1 - group["lr"] * group["weight_decay"])
            torch._foreach_add_(parameters, updates, alpha=-group["lr"])
        return loss

    def _matrix_updates(self, group: dict, parameters: list[Tensor], steps: list[int],
                        owners: dict[Tensor, int] | None, rank: int) -> list:
        beta = group["beta"]
        gradients = [parameter.grad for parameter in parameters]
        momenta = [self.state[parameter].setdefault("momentum", torch.zeros_like(parameter))
                   for parameter in parameters]
        torch._foreach_mul_(momenta, beta)
        torch._foreach_add_(momenta, gradients, alpha=1 - beta)
        owned = [index for index, parameter in enumerate(parameters)
                 if owners is None or owners[parameter] == rank]
        results: list[Tensor | None] = [None] * len(parameters)
        if owned:
            owned_momenta = [momenta[i] for i in owned]
            owned_steps = [steps[i] for i in owned]
            # Matches Optax's bias-corrected Nesterov form, operation by operation.
            if group["nesterov"]:
                updates = torch._foreach_mul(owned_momenta, beta)
                torch._foreach_div_(updates, [1 - beta ** (step + 1) for step in owned_steps])
                corrections = torch._foreach_mul([gradients[i] for i in owned], 1 - beta)
                torch._foreach_div_(corrections, [1 - beta ** step for step in owned_steps])
                torch._foreach_add_(updates, corrections)
            else:
                updates = torch._foreach_div(owned_momenta,
                                             [1 - beta ** step for step in owned_steps])
            updates = _orthogonalize(updates, group["ns_steps"], group["eps"], self.ns_dtype)
            torch._foreach_mul_(updates, [math.sqrt(max(1.0, parameters[i].shape[0]
                                                        / parameters[i].shape[1]))
                                          for i in owned])
            for index, update in zip(owned, updates):
                results[index] = update
        return [(parameter, group, result) for parameter, result in zip(parameters, results)]

    def _adam_update(self, group: dict, parameters: list[Tensor], steps: list[int]) -> None:
        b1, b2, eps, lr = group["adam_b1"], group["adam_b2"], group["eps"], group["lr"]
        gradients = [parameter.grad for parameter in parameters]
        first = [self.state[p].setdefault("exp_avg", torch.zeros_like(p)) for p in parameters]
        second = [self.state[p].setdefault("exp_avg_sq", torch.zeros_like(p)) for p in parameters]
        torch._foreach_mul_(first, b1)
        torch._foreach_add_(first, gradients, alpha=1 - b1)
        torch._foreach_mul_(second, b2)
        torch._foreach_addcmul_(second, gradients, gradients, value=1 - b2)
        if group["nesterov"]:
            first_hat = torch._foreach_mul(first, b1)
            torch._foreach_div_(first_hat, [1 - b1 ** (step + 1) for step in steps])
            corrections = torch._foreach_mul(gradients, 1 - b1)
            torch._foreach_div_(corrections, [1 - b1 ** step for step in steps])
            torch._foreach_add_(first_hat, corrections)
        else:
            first_hat = torch._foreach_div(first, [1 - b1 ** step for step in steps])
        denominator = torch._foreach_div(second, [1 - b2 ** step for step in steps])
        torch._foreach_sqrt_(denominator)
        torch._foreach_add_(denominator, eps)
        if group["adam_weight_decay"]:
            torch._foreach_mul_(parameters, 1 - lr * group["adam_weight_decay"])
        torch._foreach_addcdiv_(parameters, first_hat, denominator, value=-lr)
