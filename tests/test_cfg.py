import pytest
import torch

from colormf.model import PixelMeanFlowB
from colormf.pmf import meanflow_terms, sample_guidance_scale

TINY = dict(resolution=16, patch_size=4, hidden_size=32, depth=4, heads=4, aux_head_depth=2,
            pca_channels=8, conditioning={"mode": "separate", "reinject": True})


def _pair():
    torch.manual_seed(0)
    base = PixelMeanFlowB(**TINY).eval()
    # A fresh model starts with near-identity blocks, where prefix tokens cannot reach
    # the outputs; perturb every weight so time/omega tokens matter, as in a trained model.
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    cfg = PixelMeanFlowB(**TINY, cfg=True).eval()
    missing, unexpected = cfg.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("omega_embedder.", "null_condition")) for k in missing)
    return base, cfg


def test_cfg_model_initialised_from_plain_weights_matches_it_for_any_omega():
    base, cfg = _pair()
    z, L = torch.randn(2, 2, 16, 16), torch.randn(2, 1, 16, 16)
    r, t = torch.tensor([0.0, 0.3]), torch.tensor([1.0, 0.7])
    with torch.no_grad():
        u0, v0 = base(z, L, r, t)
        for omega in (1.0, 3.0, 8.0):
            u1, v1 = cfg(z, L, r, t, omega=torch.full((2,), omega))
            torch.testing.assert_close(u1, u0)
            torch.testing.assert_close(v1, v0)


def test_null_condition_removes_luminance():
    _, cfg = _pair()
    z, r, t = torch.randn(1, 2, 16, 16), torch.zeros(1), torch.ones(1)
    drop = torch.tensor([False])
    with torch.no_grad():
        a, _ = cfg(z, torch.randn(1, 1, 16, 16), r, t, keep_condition=drop)
        b, _ = cfg(z, torch.randn(1, 1, 16, 16), r, t, keep_condition=drop)
        c, _ = cfg(z, torch.randn(1, 1, 16, 16), r, t, keep_condition=torch.tensor([True]))
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, c)


def test_guidance_inputs_need_a_cfg_model():
    base, _ = _pair()
    z, L = torch.randn(1, 2, 16, 16), torch.randn(1, 1, 16, 16)
    with pytest.raises(ValueError):
        base(z, L, torch.zeros(1), torch.ones(1), omega=torch.ones(1))


def test_guidance_scale_sampler_range():
    omega = sample_guidance_scale(10000, torch.device("cpu"), 7.0, torch.Generator().manual_seed(0))
    assert float(omega.min()) >= 1.0 and float(omega.max()) <= 8.0
    # log-uniform on [1, 8]: median about sqrt(8)
    assert abs(float(omega.median()) - 8 ** 0.5) < 0.1


def test_cfg_training_target_and_gradients():
    _, cfg = _pair()
    cfg.train()
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    terms = meanflow_terms(cfg, x, L, generator=torch.Generator().manual_seed(1),
                           split_diagonal_jvp=True, data_proportion=0.5,
                           cfg_max_scale=7.0, cfg_dropout=0.25)
    plain = meanflow_terms(cfg, x, L, generator=torch.Generator().manual_seed(1),
                           split_diagonal_jvp=True, data_proportion=0.5)
    assert torch.isfinite(terms.total_loss)
    terms.total_loss.backward()
    grads = [p.grad for p in cfg.omega_embedder.parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    assert cfg.null_condition.grad is not None
    # Guidance changes the regression target for at least some examples.
    assert not torch.allclose(terms.velocity_target, plain.velocity_target)


def test_cfg_with_full_dropout_uses_the_plain_target():
    _, cfg = _pair()
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    with torch.no_grad():
        guided = meanflow_terms(cfg, x, L, generator=torch.Generator().manual_seed(2),
                                split_diagonal_jvp=True, data_proportion=0.5,
                                cfg_max_scale=7.0, cfg_dropout=0.999999)
        plain = meanflow_terms(cfg, x, L, generator=torch.Generator().manual_seed(2),
                               split_diagonal_jvp=True, data_proportion=0.5)
    # Same noise and times (CFG draws its extra randomness after sampling them).
    torch.testing.assert_close(guided.velocity_target, plain.velocity_target)


def test_sampling_accepts_omega():
    _, cfg = _pair()
    out = cfg.sample(torch.zeros(1, 1, 16, 16), seed=1, image_ids=["a"], noise_scale=0.25, omega=2.0)
    assert out.shape == (1, 2, 16, 16) and torch.isfinite(out).all()


def test_patch_keep_masks_only_the_dropped_patches():
    _, cfg = _pair()
    z, L = torch.randn(1, 2, 16, 16), torch.randn(1, 1, 16, 16)
    r, t = torch.zeros(1), torch.ones(1)
    keep_all = torch.ones(1, cfg.num_spatial_tokens, dtype=torch.bool)
    with torch.no_grad():
        full, _ = cfg(z, L, r, t)
        same, _ = cfg(z, L, r, t, keep_condition=keep_all)
        partial = keep_all.clone(); partial[0, :4] = False
        masked, _ = cfg(z, L, r, t, keep_condition=partial)
        # Masking whole examples and masking every patch are the same null condition.
        none, _ = cfg(z, L, r, t, keep_condition=torch.tensor([False]))
        every, _ = cfg(z, L, r, t, keep_condition=torch.zeros_like(keep_all))
    assert torch.allclose(full, same)
    assert not torch.allclose(full, masked)
    assert torch.allclose(none, every)


def test_random_patch_keep_ratio():
    from colormf.pmf import random_patch_keep
    keep = random_patch_keep(512, 256, 0.25, 0.75, torch.device("cpu"), torch.Generator().manual_seed(0))
    hidden = 1 - keep.float().mean(1)
    assert keep.shape == (512, 256) and 0.1 < hidden.min() and hidden.max() < 0.9
    assert abs(float(hidden.mean()) - 0.5) < 0.03


def test_project_guidance_removes_the_parallel_part():
    from colormf.pmf import project_guidance
    reference = torch.randn(3, 2, 4, 4)
    direction = 2.0 * reference + torch.randn(3, 2, 4, 4)
    orthogonal = project_guidance(direction, reference, 0.0)
    assert torch.allclose((orthogonal.flatten(1) * reference.flatten(1)).sum(1), torch.zeros(3), atol=1e-4)
    assert torch.allclose(project_guidance(direction, reference, 1.0), direction, atol=1e-5)


@pytest.mark.parametrize("eta", [None, 0.0])
def test_masked_cfg_training_target_and_gradients(eta):
    _, cfg = _pair()
    cfg.train()
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    kwargs = dict(generator=torch.Generator().manual_seed(1), split_diagonal_jvp=True, data_proportion=0.5)
    terms = meanflow_terms(cfg, x, L, cfg_max_scale=7.0, cfg_dropout=0.5, cfg_mode="mask",
                           cfg_apg_eta=eta, **kwargs)
    plain = meanflow_terms(cfg, x, L, **{**kwargs, "generator": torch.Generator().manual_seed(1)})
    assert torch.isfinite(terms.total_loss)
    terms.total_loss.backward()
    assert cfg.null_condition.grad is not None and cfg.null_condition.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in cfg.omega_embedder.parameters())
    assert not torch.allclose(terms.velocity_target, plain.velocity_target)


def _interval_model():
    base, _ = _pair()
    model = PixelMeanFlowB(**TINY, cfg=True, cfg_interval=True).eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith(("omega_embedder.", "null_condition", "t_min_embedder.", "t_max_embedder."))
               for k in missing)
    return base, model


def test_interval_model_from_plain_weights_matches_it():
    base, model = _interval_model()
    z, L = torch.randn(2, 2, 16, 16), torch.randn(2, 1, 16, 16)
    r, t = torch.tensor([0.0, 0.3]), torch.tensor([1.0, 0.7])
    with torch.no_grad():
        u0, _ = base(z, L, r, t)
        u1, _ = model(z, L, r, t, omega=torch.full((2,), 3.0),
                      t_min=torch.tensor([0.1, 0.2]), t_max=torch.tensor([0.7, 0.9]))
    assert torch.allclose(u0, u1, atol=1e-6)
    with pytest.raises(ValueError, match="cfg_interval"):
        base(z, L, r, t, t_min=torch.zeros(2))


@pytest.mark.parametrize("mode", ["null", "mask"])
def test_interval_training_and_sampling(mode):
    _, model = _interval_model()
    model.train()
    x, L = torch.randn(4, 2, 16, 16) * 0.3, torch.rand(4, 1, 16, 16) * 2 - 1
    terms = meanflow_terms(model, x, L, generator=torch.Generator().manual_seed(3), split_diagonal_jvp=True,
                           data_proportion=0.5, cfg_max_scale=7.0, cfg_dropout=0.25, cfg_mode=mode,
                           cfg_interval=True, cfg_apg_eta=0.0 if mode == "mask" else None)
    assert torch.isfinite(terms.total_loss)
    terms.total_loss.backward()
    for embedder in (model.t_min_embedder, model.t_max_embedder, model.omega_embedder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in embedder.parameters())
    model.eval()
    ab = model.sample(L[:2], seed=1, omega=2.0, cfg_interval=(0.1, 0.7))
    assert ab.shape == (2, 2, 16, 16) and torch.isfinite(ab).all()


def test_condition_dropped_only_on_diagonal_rows():
    from colormf.pmf import condition_keep
    generator = torch.Generator().manual_seed(5)
    for _ in range(50):
        keep = condition_keep(16, 0.5, torch.device("cpu"), generator, diagonal_count=8)
        dropped = (~keep).nonzero().flatten().tolist()
        assert dropped == list(range(len(dropped))) and len(dropped) <= 8
    rates = torch.stack([~condition_keep(1000, 0.1, torch.device("cpu"), generator, 500)
                         for _ in range(20)]).float().mean()
    assert abs(float(rates) - 0.1) < 0.01
