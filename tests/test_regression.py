import pytest
import torch

from colormf.model import PixelMeanFlowB
from colormf.pmf import meanflow_terms

TINY = dict(resolution=16, patch_size=4, hidden_size=32, depth=4, heads=4, aux_head_depth=2,
            pca_channels=8, conditioning={"mode": "separate", "reinject": True})


def _model(**kwargs):
    torch.manual_seed(0)
    return PixelMeanFlowB(**TINY, **kwargs)


def test_regression_target_is_the_colorization_and_input_is_zero():
    model = _model(deterministic=True)
    x, L = torch.rand(3, 2, 16, 16) * 2 - 1, torch.randn(3, 1, 16, 16)
    terms = meanflow_terms(model, x, L, regression=True, split_diagonal_jvp=True)
    assert torch.count_nonzero(terms.z) == 0
    torch.testing.assert_close(terms.r, torch.zeros(3))
    torch.testing.assert_close(terms.t, torch.ones(3))
    torch.testing.assert_close(terms.velocity_target, -x)
    assert torch.count_nonzero(terms.average_velocity_jvp) == 0
    # the reconstruction is the network's direct prediction of ab
    torch.testing.assert_close(terms.reconstructed_ab, -terms.u_prediction)
    terms.total_loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad and p.grad is not None)


def test_regression_applies_perceptual_and_edge_losses_to_every_example():
    model = _model(deterministic=True)
    x, L = torch.rand(4, 2, 16, 16) * 2 - 1, torch.randn(4, 1, 16, 16)
    calls = []

    def perceptual(prediction, target, L, generator=None):
        calls.append(prediction.shape[0])
        ones = torch.ones(prediction.shape[0])
        return ones, ones

    terms = meanflow_terms(model, x, L, regression=True, split_diagonal_jvp=True, perceptual_fn=perceptual,
                           lpips_weight=0.4, convnext_weight=0.1, perceptual_max_t=0.8,
                           edge_loss_enabled=True, edge_loss_weight=1.0, edge_tau=0.02)
    assert calls == [4]
    assert float(terms.perceptual_lpips_loss) == pytest.approx(1.0)
    assert torch.count_nonzero(terms.chroma_edge_loss_per_example) == 4


def test_regression_rejects_guidance():
    model = _model(deterministic=True, cfg=True)
    x, L = torch.rand(2, 2, 16, 16), torch.randn(2, 1, 16, 16)
    with pytest.raises(ValueError, match="regression"):
        meanflow_terms(model, x, L, regression=True, split_diagonal_jvp=True, cfg_max_scale=7.0)


def test_deterministic_model_ignores_the_seed_and_matches_training_input():
    model = _model(deterministic=True).eval()
    L = torch.randn(2, 1, 16, 16)
    with torch.no_grad():
        a = model.sample(L, seed=1, noise_scale=0.25)
        b = model.sample(L, seed=7, noise_scale=0.25)
        u, _ = model(torch.zeros(2, 2, 16, 16), L, torch.zeros(2), torch.ones(2))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, -u)


def test_stochastic_model_still_depends_on_the_seed():
    model = _model().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
        L = torch.randn(1, 1, 16, 16)
        assert not torch.allclose(model.sample(L, seed=1), model.sample(L, seed=2))
