import pytest

from colormf.lightning_module import PMFColorizerModule, cooldown_factor

TINY = {"resolution": 16, "patch_size": 4, "hidden_size": 32, "depth": 2, "heads": 4,
        "aux_head_depth": 1, "pca_channels": 8}


def test_linear_cooldown_is_flat_then_linear_then_final():
    kwargs = dict(start_step=100, steps=50, final_factor=0.1)
    assert cooldown_factor(0, **kwargs) == 1.0
    assert cooldown_factor(100, **kwargs) == 1.0
    assert cooldown_factor(125, **kwargs) == pytest.approx(0.55)
    assert cooldown_factor(150, **kwargs) == pytest.approx(0.1)
    assert cooldown_factor(10_000, **kwargs) == pytest.approx(0.1)


def test_one_minus_sqrt_cooldown():
    assert cooldown_factor(25, start_step=0, steps=100, shape="1-sqrt") == pytest.approx(0.5)
    assert cooldown_factor(100, start_step=0, steps=100, shape="1-sqrt") == 0.0


def _module(**kwargs):
    return PMFColorizerModule(model=TINY, **kwargs)


def test_scheduler_follows_absolute_steps():
    module = _module(lr_schedule="cooldown", learning_rate=1e-3,
                     lr_cooldown={"start_step": 1_000, "steps": 1_000})
    scheduler = module.configure_optimizers()["lr_scheduler"]["scheduler"]
    lambda_ = scheduler.lr_lambdas[0]
    assert lambda_(999) == 1.0
    assert lambda_(1_500) == pytest.approx(0.5)
    assert lambda_(2_000) == 0.0


def test_constant_schedule_is_unchanged():
    module = _module()
    lambda_ = module.configure_optimizers()["lr_scheduler"]["scheduler"].lr_lambdas[0]
    assert lambda_(0) == lambda_(10**7) == 1.0


@pytest.mark.parametrize("cooldown", [None, {"steps": 10}, {"start_step": 0, "steps": 0},
                                      {"start_step": 0, "steps": 10, "shape": "cosine"},
                                      {"start_step": 0, "steps": 10, "final_factor": 1.0},
                                      {"start_step": 0, "steps": 10, "start_epoch": 3}])
def test_invalid_cooldown_is_rejected(cooldown):
    with pytest.raises(ValueError):
        _module(lr_schedule="cooldown", lr_cooldown=cooldown)


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError):
        _module(lr_schedule="cosine")


def test_resume_may_branch_cooldown_off_constant_run_but_not_back():
    constant = {"hyper_parameters": {"lr_schedule": "constant"}}
    _module(lr_schedule="cooldown",
            lr_cooldown={"start_step": 0, "steps": 10}).on_load_checkpoint(dict(constant))
    cooled = {"hyper_parameters": {"lr_schedule": "cooldown"}}
    with pytest.raises(ValueError, match="lr_schedule"):
        _module().on_load_checkpoint(dict(cooled))
