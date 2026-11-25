"""Split JVP (no autograd through the tangent) and fused attention give the same loss and gradients."""
import pytest
import torch

from colormf.model import PixelMeanFlowB
from colormf.pmf import meanflow_terms

TINY = dict(resolution=16, patch_size=4, hidden_size=32, depth=4, heads=4, aux_head_depth=2,
            pca_channels=8, conditioning={"mode": "separate", "reinject": True})


def _model(**kwargs):
    torch.manual_seed(0)
    model = PixelMeanFlowB(**TINY, **kwargs).train()
    with torch.no_grad():
        # Residual gates and heads start at zero; perturb so every path carries gradient.
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    return model


def _loss_and_grads(model, split_jvp, sdpa=False, **kwargs):
    model.zero_grad()
    model.sdpa_attention = sdpa
    torch.manual_seed(3)
    x, L = torch.randn(6, 2, 16, 16) * 0.3, torch.rand(6, 1, 16, 16) * 2 - 1
    terms = meanflow_terms(model, x, L, generator=torch.Generator().manual_seed(1),
                           split_jvp=split_jvp, **kwargs)
    terms.total_loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return terms, grads


CASES = {
    "leading_diagonal": ({}, dict(split_diagonal_jvp=True, data_proportion=0.5)),
    "all_rows_jvp": ({}, dict(split_diagonal_jvp=False, data_proportion=0.5)),
    "masked_cfg_apg": ({"cfg": True}, dict(split_diagonal_jvp=True, data_proportion=0.5,
                                           cfg_max_scale=7.0, cfg_dropout=0.5, cfg_mode="mask",
                                           cfg_apg_eta=0.0)),
    "cfg_interval": ({"cfg": True, "cfg_interval": True},
                     dict(split_diagonal_jvp=True, data_proportion=0.5, cfg_max_scale=7.0,
                          cfg_dropout=0.5, cfg_mode="mask", cfg_interval=True)),
}


@pytest.mark.parametrize("case", CASES)
def test_split_jvp_matches_fused(case):
    model_kwargs, kwargs = CASES[case]
    model = _model(**model_kwargs)
    fused, fused_grads = _loss_and_grads(model, False, **kwargs)
    split, split_grads = _loss_and_grads(model, True, **kwargs)
    assert torch.allclose(split.total_loss, fused.total_loss, rtol=1e-5, atol=1e-6)
    assert torch.allclose(split.average_velocity_jvp, fused.average_velocity_jvp, atol=1e-5)
    assert torch.allclose(split.velocity_target, fused.velocity_target, atol=1e-5)
    assert split_grads.keys() == fused_grads.keys() and fused_grads
    for name, grad in fused_grads.items():
        assert torch.allclose(split_grads[name], grad, rtol=1e-4, atol=1e-6), name


def test_sdpa_forward_matches_manual_attention():
    model = _model(cfg=True).eval()
    z, L = torch.randn(3, 2, 16, 16), torch.rand(3, 1, 16, 16) * 2 - 1
    r, t = torch.rand(3) * 0.5, 0.5 + torch.rand(3) * 0.5
    with torch.no_grad():
        manual = model(z, L, r, t, sdpa=False)
        fused = model(z, L, r, t, sdpa=True)
    for a, b in zip(manual, fused):
        assert torch.allclose(a, b, atol=1e-5)


def test_split_jvp_with_sdpa_matches_fused_manual():
    model = _model(cfg=True)
    kwargs = CASES["masked_cfg_apg"][1]
    fused, fused_grads = _loss_and_grads(model, False, **kwargs)
    split, split_grads = _loss_and_grads(model, True, sdpa=True, **kwargs)
    assert torch.allclose(split.total_loss, fused.total_loss, rtol=1e-4)
    for name, grad in fused_grads.items():
        assert torch.allclose(split_grads[name], grad, rtol=1e-3, atol=1e-5), name


def test_jvp_runs_manual_attention_with_sdpa_model():
    """The fused path of an SDPA model still differentiates forward-mode through attention."""
    model = _model()
    kwargs = CASES["leading_diagonal"][1]
    reference, _ = _loss_and_grads(model, False, **kwargs)
    fused_sdpa, _ = _loss_and_grads(model, False, sdpa=True, **kwargs)
    assert torch.allclose(fused_sdpa.average_velocity_jvp, reference.average_velocity_jvp, atol=1e-5)
