import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from colormf.optimizer import Muon

SHAPES = [(6, 4), (4, 6), (8, 8), (3, 5), (5,), (1, 3, 4), (2, 7), (7, 7)]
STEPS = 3


def _parameters():
    generator = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter(torch.randn(shape, generator=generator)) for shape in SHAPES]


def _gradients(step):
    generator = torch.Generator().manual_seed(100 + step)
    return [torch.randn(shape, generator=generator) for shape in SHAPES]


def _run(parameters, optimizer):
    for step in range(STEPS):
        for parameter, gradient in zip(parameters, _gradients(step)):
            parameter.grad = gradient
        optimizer.step()
    return [parameter.detach().clone() for parameter in parameters]


def _worker(rank, world_size, port, expected, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        parameters = _parameters()
        optimizer = Muon(parameters, lr=1e-2, weight_decay=0.1, distributed=True)
        result = _run(parameters, optimizer)
        owned = sorted({owner for owner in optimizer._owners.values()})
        queue.put((rank, all(torch.equal(a, b) for a, b in zip(result, expected)), owned))
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


@pytest.mark.parametrize("world_size", [2, 3])
def test_distributed_newton_schulz_is_bit_identical(world_size):
    parameters = _parameters()
    expected = _run(parameters, Muon(parameters, lr=1e-2, weight_decay=0.1))
    queue = mp.get_context("spawn").SimpleQueue()
    mp.spawn(_worker, args=(world_size, _free_port(), expected, queue), nprocs=world_size)
    results = sorted(queue.get() for _ in range(world_size))
    assert [identical for _, identical, _ in results] == [True] * world_size
    # Every rank owns at least one matrix, so the work really is split.
    assert results[0][2] == list(range(world_size))


def test_distributed_flag_without_process_group_matches_default():
    first, second = _parameters(), _parameters()
    expected = _run(first, Muon(first, lr=1e-2))
    result = _run(second, Muon(second, lr=1e-2, distributed=True))
    assert all(torch.equal(a, b) for a, b in zip(result, expected))
