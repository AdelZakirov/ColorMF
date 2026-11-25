import pytest
import torch
from torch import nn

from colormf.lightning_module import PMFColorizerModule
from colormf.pmf import meanflow_terms
from colormf.repa import RepaEncoder, alignment_loss, repa_projector

TINY = {"resolution": 16, "patch_size": 4, "hidden_size": 32, "depth": 4, "heads": 4,
        "aux_head_depth": 2, "pca_channels": 8}


class PatchFeatures(nn.Module):
    """Stand-in encoder: one CLS-like prefix token plus 4x4 patch means."""

    def __init__(self, dim=8):
        super().__init__()
        self.proj = nn.Linear(3, dim)

    def forward(self, pixel_values):
        patches = nn.functional.avg_pool2d(pixel_values, 4).flatten(2).transpose(1, 2)
        tokens = self.proj(patches)
        return torch.cat([tokens.mean(1, keepdim=True), tokens], dim=1)


def test_alignment_loss_is_one_minus_cosine():
    a = torch.randn(2, 5, 7)
    assert torch.allclose(alignment_loss(a, a), torch.zeros(2), atol=1e-6)
    assert torch.allclose(alignment_loss(a, -a), torch.full((2,), 2.0), atol=1e-6)
    with pytest.raises(ValueError):
        alignment_loss(a, a[:, :4])


def test_encoder_drops_prefix_tokens_and_is_frozen():
    encoder = RepaEncoder(network=PatchFeatures(), prefix_tokens=1)
    features = encoder(torch.rand(2, 3, 16, 16))
    assert features.shape == (2, 16, 8)
    assert not any(p.requires_grad for p in encoder.network.parameters())


def _module():
    module = PMFColorizerModule(model=TINY, repa_enabled=True, repa_weight=0.5, repa_depth=1,
                                repa_feature_dim=8, repa_projector_dim=16, ema_enabled=False)
    module._repa_encoder = RepaEncoder(network=PatchFeatures(), prefix_tokens=1)
    return module


def test_repa_aligns_only_diagonal_rows_and_trains_projector_and_shared_blocks():
    module = _module()
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    seen = []

    def repa_fn(hidden, ab, luminance):
        seen.append(hidden.shape[0])
        return module._repa_alignment(hidden, ab, luminance)

    terms = meanflow_terms(module.model, x, L, generator=torch.Generator().manual_seed(0),
                           split_diagonal_jvp=True, data_proportion=0.5,
                           repa_fn=repa_fn, repa_weight=0.5, repa_depth=1)
    assert seen == [2] and terms.repa_loss is not None and 0 < terms.repa_loss < 2
    terms.total_loss.backward()
    assert module.repa_projector[0].weight.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in module.model.shared_blocks[0].parameters() if p.grad is not None) > 0

    without = meanflow_terms(module.model, x, L, generator=torch.Generator().manual_seed(0),
                             split_diagonal_jvp=True, data_proportion=0.5)
    # Same noise and times: the difference is exactly the weighted REPA term.
    torch.testing.assert_close(terms.total_loss - without.total_loss,
                               0.5 * terms.repa_loss.detach(), rtol=1e-4, atol=1e-5)


def test_repa_requires_leading_diagonal_path():
    module = _module()
    x, L = torch.randn(2, 2, 16, 16), torch.rand(2, 1, 16, 16)
    with pytest.raises(ValueError, match="REPA"):
        meanflow_terms(module.model, x, L, r=torch.tensor([0.2, 0.5]), t=torch.tensor([0.5, 0.9]),
                       split_diagonal_jvp=True, repa_fn=module._repa_alignment,
                       repa_weight=0.5, repa_depth=1)


def test_projector_is_outside_inference_weights():
    keys = _module().state_dict().keys()
    assert any(k.startswith("repa_projector.") for k in keys)
    assert not any(k.startswith("model.") and "repa" in k for k in keys)


def test_invalid_repa_settings_are_rejected():
    with pytest.raises(ValueError):
        PMFColorizerModule(model=TINY, repa_enabled=True, repa_depth=3)  # only 2 shared blocks
    with pytest.raises(ValueError):
        PMFColorizerModule(model=TINY, repa_enabled=True, repa_weight=0.0)


def test_projector_shapes():
    projector = repa_projector(32, 8, 16)
    assert projector(torch.randn(2, 16, 32)).shape == (2, 16, 8)
