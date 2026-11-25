import pytest
import torch

from colormf.optimizer import Muon, _newton_schulz, _orthogonalize
from tests.muon_reference import ReferenceMuon

# Repeated shapes (batched together), a transposed pair, and non-matrix tensors.
SHAPES = [(6, 4), (4, 6), (6, 4), (8, 8), (8, 8), (3, 5), (5,), (7,), (1, 3, 4), (2, 7)]


def _run(optimizer_class, device, steps=4, **kwargs):
    generator = torch.Generator().manual_seed(0)
    parameters = [torch.nn.Parameter(torch.randn(shape, generator=generator).to(device))
                  for shape in SHAPES]
    optimizer = optimizer_class(parameters, lr=1e-2, weight_decay=0.1,
                                adam_weight_decay=0.05, **kwargs)
    for step in range(steps):
        gradients = torch.Generator().manual_seed(100 + step)
        for parameter in parameters:
            parameter.grad = torch.randn(parameter.shape, generator=gradients).to(device)
        optimizer.step()
    return parameters, optimizer


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_foreach_muon_matches_per_parameter_reference(device, nesterov):
    new, new_optimizer = _run(Muon, device, nesterov=nesterov)
    old, old_optimizer = _run(ReferenceMuon, device, nesterov=nesterov)
    for parameter, reference in zip(new, old):
        if parameter.ndim == 2:
            # Batched Newton-Schulz may round differently from one matrix at a time.
            torch.testing.assert_close(parameter, reference, rtol=1e-5, atol=1e-6)
        else:
            # The AdamW branch is the same elementwise math: bit-identical.
            assert torch.equal(parameter, reference)
    for parameter, reference in zip(new, old):
        for key, value in old_optimizer.state[reference].items():
            mine = new_optimizer.state[parameter][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(mine, value, rtol=1e-5, atol=1e-6)
            else:
                assert mine == value


def test_orthogonalize_matches_single_matrix_newton_schulz():
    generator = torch.Generator().manual_seed(3)
    updates = [torch.randn(shape, generator=generator) for shape in [(6, 4), (4, 6), (6, 4), (5, 5)]]
    for batched, update in zip(_orthogonalize(updates, 5, 1e-8), updates):
        torch.testing.assert_close(batched, _newton_schulz(update), rtol=1e-5, atol=1e-6)


def test_bfloat16_newton_schulz_stays_close_to_float32():
    generator = torch.Generator().manual_seed(5)
    updates = [torch.randn(shape, generator=generator) for shape in [(6, 4), (4, 6), (5, 5)]]
    reference = _orthogonalize(updates, 5, 1e-8)
    for low, high in zip(_orthogonalize(updates, 5, 1e-8, torch.bfloat16), reference):
        assert low.dtype == high.dtype == torch.float32
        cosine = torch.nn.functional.cosine_similarity(low.flatten(), high.flatten(), dim=0)
        assert cosine > 0.999
