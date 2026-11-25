import pytest
import torch

from colormf import model as model_module
from colormf.model import PixelMeanFlowB, gray_rgb_from_L
from colormf.pmf import meanflow_terms

TINY = dict(resolution=16, patch_size=4, hidden_size=32, depth=4, heads=4, aux_head_depth=2,
            pca_channels=8, conditioning={"mode": "separate", "reinject": True})
SEMANTIC = {"encoder": "stub-encoder", "feature_dim": 12}


class StubEncoder:
    """Deterministic stand-in for DINOv3: per-patch mean of each RGB channel, tiled to 12 dims."""

    def __call__(self, rgb, bool_masked_pos=None):
        patches = torch.nn.functional.avg_pool2d(rgb.float(), 4)  # [B, 3, 4, 4]
        tokens = patches.flatten(2).transpose(1, 2)  # [B, 16, 3]
        tokens = torch.cat([tokens, tokens ** 2, tokens.sin(), tokens.cos()], dim=-1)
        if bool_masked_pos is not None:  # a fixed "mask token" for hidden patches
            tokens = torch.where(bool_masked_pos[..., None], torch.full_like(tokens, -1.0), tokens)
        return tokens


@pytest.fixture(autouse=True)
def stub_encoder(monkeypatch):
    monkeypatch.setitem(model_module._SEMANTIC_ENCODERS, ("stub-encoder", "cpu", False), StubEncoder())


def _pair():
    torch.manual_seed(0)
    base = PixelMeanFlowB(**TINY).eval()
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    semantic = PixelMeanFlowB(**TINY, semantic=SEMANTIC).eval()
    missing, unexpected = semantic.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("semantic_norm.", "semantic_proj.")) for k in missing)
    return base, semantic


def test_gray_rgb_from_L_is_neutral_and_matches_lab_endpoints():
    L = torch.tensor([-1.0, 0.0, 1.0]).reshape(3, 1, 1, 1)
    rgb = gray_rgb_from_L(L)
    assert rgb.shape == (3, 3, 1, 1)
    assert torch.allclose(rgb[:, 0], rgb[:, 1]) and torch.allclose(rgb[:, 1], rgb[:, 2])
    # L* 0 -> black, L* 100 -> white, L* 50 -> sRGB ~0.466 (119/255).
    assert torch.allclose(rgb[:, 0].flatten(), torch.tensor([0.0, 0.4663, 1.0]), atol=2e-3)


def test_semantic_model_from_plain_weights_matches_it():
    base, semantic = _pair()
    z, L = torch.randn(2, 2, 16, 16), torch.rand(2, 1, 16, 16) * 2 - 1
    r, t = torch.tensor([0.0, 0.3]), torch.tensor([1.0, 0.7])
    with torch.no_grad():
        u0, v0 = base(z, L, r, t)
        u1, v1 = semantic(z, L, r, t)
        u2, _ = semantic(z, L, r, t, semantic=semantic.semantic_features(L))
    assert torch.allclose(u0, u1, atol=1e-6) and torch.allclose(v0, v1, atol=1e-6)
    assert torch.allclose(u1, u2)
    # The frozen encoder is never part of the saved weights.
    assert not any("encoder" in key or "network" in key for key in semantic.state_dict())


def test_semantic_projection_learns_and_changes_outputs():
    _, semantic = _pair()
    semantic.train()
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    tokens = semantic.semantic_features(L)
    terms = meanflow_terms(semantic, x, L, generator=torch.Generator().manual_seed(1),
                           split_diagonal_jvp=True, data_proportion=0.5, semantic=tokens)
    assert torch.isfinite(terms.total_loss)
    terms.total_loss.backward()
    grad = semantic.semantic_proj._flax_linear.weight.grad
    assert grad is not None and grad.abs().sum() > 0
    with torch.no_grad():
        semantic.semantic_proj._flax_linear.weight.add_(0.1 * torch.randn_like(grad))
        z, r, t = torch.randn(4, 2, 16, 16), torch.zeros(4), torch.ones(4)
        changed, _ = semantic(z, L, r, t, semantic=tokens)
        other, _ = semantic(z, L, r, t, semantic=tokens.roll(1, dims=0))
    assert not torch.allclose(changed, other)


def test_sampling_computes_semantic_features():
    _, semantic = _pair()
    L = torch.rand(2, 1, 16, 16) * 2 - 1
    ab = semantic.sample(L, seed=3, times=(1.0, 0.5, 0.0))
    assert ab.shape == (2, 2, 16, 16) and torch.isfinite(ab).all()


def test_semantic_input_needs_a_semantic_model():
    base, _ = _pair()
    z, L = torch.randn(1, 2, 16, 16), torch.randn(1, 1, 16, 16)
    with pytest.raises(ValueError, match="semantic"):
        base(z, L, torch.zeros(1), torch.ones(1), semantic=torch.zeros(1, 16, 12))


@pytest.mark.parametrize("data_proportion", [0.0, 1.0])
def test_semantic_tokens_reach_every_diagonal_path(data_proportion):
    # Validation batches can be all-diagonal or have no diagonal rows at all.
    _, semantic = _pair()
    semantic.train()
    x, L = torch.randn(3, 2, 16, 16) * 0.3, torch.rand(3, 1, 16, 16) * 2 - 1
    tokens = semantic.semantic_features(L)
    for split in (True, False):
        terms = meanflow_terms(semantic, x, L, generator=torch.Generator().manual_seed(2),
                               split_diagonal_jvp=split, data_proportion=data_proportion,
                               semantic=tokens)
        assert torch.isfinite(terms.total_loss)


def test_masked_cfg_masks_the_semantic_encoder_too():
    torch.manual_seed(0)
    model = PixelMeanFlowB(**TINY, semantic=SEMANTIC, cfg=True).train()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    calls = []
    original = model.semantic_features

    def spy(L_in, masked=None):
        calls.append(masked)
        return original(L_in, masked=masked)

    model.semantic_features = spy
    tokens = original(L)
    terms = meanflow_terms(model, x, L, generator=torch.Generator().manual_seed(1), split_diagonal_jvp=True,
                           data_proportion=0.5, cfg_max_scale=7.0, cfg_dropout=0.5, cfg_mode="mask",
                           cfg_apg_eta=0.0, semantic=tokens)
    assert torch.isfinite(terms.total_loss)
    assert len(calls) == 1 and calls[0] is not None and calls[0].shape == (4, 16)
    hidden = calls[0].float().mean(1)
    assert bool(((hidden > 0) & (hidden < 1)).all())
    masked_tokens = original(L, masked=calls[0])
    assert not torch.allclose(masked_tokens, tokens)
    terms.total_loss.backward()
    assert model.semantic_proj._flax_linear.weight.grad is not None
