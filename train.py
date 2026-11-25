"""Train conditional pMF colorization with Lightning-native DDP."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import mlflow
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, MLFlowLogger

from colormf.data import PaletteDataModule
from colormf.lightning_module import PMFColorizerModule
from colormf.pmf import make_jvp_call
from colormf.profiling import StepProfiler, StepTimer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--init-from",
        default=None,
        help="checkpoint to load model weights from; optimizer, scheduler, "
        "step counter and EMA start fresh",
    )
    parser.add_argument(
        "--init-ema-variant",
        default=None,
        help="with --init-from, load this EMA variant (e.g. 1000) instead of "
        "the raw training weights",
    )
    parser.add_argument("--mlflow-run-id", default=None)
    args = parser.parse_args()
    if args.resume and args.init_from:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.init_ema_variant and not args.init_from:
        parser.error("--init-ema-variant requires --init-from")
    return args


def build_logger(config: dict, run_id: str | None = None):
    logger_config = config.get("logger", {})
    logger_type = logger_config.get("type", "csv").lower()
    if logger_type == "mlflow":
        return MLFlowLogger(
            experiment_name=logger_config.get("experiment_name", "tmp"),
            run_name=logger_config.get("run_name"),
            tracking_uri=logger_config.get(
                "tracking_uri", "sqlite:///./mlflow.db"
            ),
            log_model=logger_config.get("log_model", False),
            artifact_location=logger_config.get(
                "artifact_location", "file:./mlartifacts"
            ),
            save_dir=training_log_dir(config),
            run_id=run_id if run_id is not None else logger_config.get("run_id"),
            # False queues metric writes to MLflow's background thread, so rank 0 does
            # not stall every rank while SQLite on NFS commits.
            synchronous=logger_config.get("synchronous"),
        )
    if logger_type == "csv":
        return CSVLogger(training_log_dir(config))
    raise ValueError(f"unsupported logger type: {logger_type}")


def training_log_dir(config: dict) -> str:
    return config.get("log_dir", "logs")


def validation_trainer_kwargs(training: dict) -> dict:
    interval_steps = training.get("validation_check_interval_steps")
    every_n_epochs = training.get("validation_every_n_epochs")
    if interval_steps is not None and every_n_epochs is not None:
        raise ValueError(
            "set at most one of validation_check_interval_steps and validation_every_n_epochs")
    if every_n_epochs is not None:
        if isinstance(every_n_epochs, bool) or not isinstance(every_n_epochs, int) \
                or every_n_epochs <= 0:
            raise ValueError("validation_every_n_epochs must be a positive integer")
        return {"check_val_every_n_epoch": every_n_epochs}
    if interval_steps is None:
        return {}
    if isinstance(interval_steps, bool) or not isinstance(interval_steps, int):
        raise ValueError("validation_check_interval_steps must be a positive integer")
    if interval_steps <= 0:
        raise ValueError("validation_check_interval_steps must be a positive integer")
    accumulation = training.get("accumulate_grad_batches", 1)
    if isinstance(accumulation, bool) or not isinstance(accumulation, int) or accumulation <= 0:
        raise ValueError("accumulate_grad_batches must be a positive integer")
    return {
        "val_check_interval": interval_steps * accumulation,
        "check_val_every_n_epoch": None,
    }


def logging_trainer_kwargs(training: dict) -> dict:
    log_every_n_steps = training.get("log_every_n_steps", 1)
    if (
        isinstance(log_every_n_steps, bool)
        or not isinstance(log_every_n_steps, int)
        or log_every_n_steps <= 0
    ):
        raise ValueError("log_every_n_steps must be a positive integer")
    return {"log_every_n_steps": log_every_n_steps}


def profiler_callbacks(training: dict) -> list:
    """Optional one-shot profiler window: training.profile = {dir, skip, warmup, active}."""
    callbacks = []
    settings = training.get("profile")
    if settings:
        callbacks.append(StepProfiler(settings["dir"], skip=settings.get("skip", 300),
                                      warmup=settings.get("warmup", 3),
                                      active=settings.get("active", 10)))
    timer = training.get("step_timer")
    if timer:
        callbacks.append(StepTimer(timer["path"], skip=timer.get("skip", 100),
                                   steps=timer.get("steps", 200), label=timer.get("label", "")))
    return callbacks


def checkpoint_callback_kwargs(training: dict) -> dict:
    every_n_epochs = training.get("checkpoint_every_n_epochs", 1)
    if isinstance(every_n_epochs, bool) or not isinstance(every_n_epochs, int):
        raise ValueError("checkpoint_every_n_epochs must be a positive integer")
    if every_n_epochs <= 0:
        raise ValueError("checkpoint_every_n_epochs must be a positive integer")
    kwargs = {"every_n_epochs": every_n_epochs}
    # Without a monitored metric Lightning keeps only the newest epoch file; -1 keeps all.
    if "checkpoint_save_top_k" in training:
        save_top_k = training["checkpoint_save_top_k"]
        if isinstance(save_top_k, bool) or not isinstance(save_top_k, int) or save_top_k < -1:
            raise ValueError("checkpoint_save_top_k must be an integer >= -1")
        kwargs["save_top_k"] = save_top_k
    return kwargs


def configure_model_compile(module: PMFColorizerModule, training: dict) -> None:
    compile_mode = training.get("compile_mode")
    compile_jvp = training.get("compile_jvp", False)
    if not isinstance(compile_jvp, bool):
        raise ValueError("compile_jvp must be a boolean")
    if compile_mode is None:
        if compile_jvp:
            raise ValueError("compile_jvp requires compile_mode")
        return
    if not isinstance(compile_mode, str) or not compile_mode:
        raise ValueError("compile_mode must be a non-empty string or null")
    if not hasattr(torch, "compile"):
        raise RuntimeError("the installed PyTorch does not provide torch.compile")
    eager_forward = module.model.forward
    module.model.forward = torch.compile(module.model.forward, mode=compile_mode)
    module.model.auxiliary_direction = torch.compile(
        module.model.auxiliary_direction, mode=compile_mode
    )
    if compile_jvp:
        # A compiled forward alone falls back to eager inside torch.func.jvp; compile
        # the whole JVP call, traced from the eager forward.
        module.jvp_call = torch.compile(make_jvp_call(eager_forward), mode=compile_mode)
        # Under DDP, Dynamo's DDPOptimizer splits graphs at bucket boundaries, which
        # fails on func.jvp's functorch wrappers ("Cannot access storage of
        # TensorWrapper"). Compile whole graphs; DDP still all-reduces gradients.
        torch._dynamo.config.optimize_ddp = False


def _tag_value(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def log_mlflow_metadata(logger, config: dict, module: PMFColorizerModule) -> None:
    if not isinstance(logger, MLFlowLogger):
        return
    data = config.get("data", {})
    training = config.get("training", {})
    tags = {
        "runtime/mlflow_version": mlflow.__version__,
        "runtime/python_version": sys.version.split()[0],
        "runtime/pytorch_version": torch.__version__,
        "runtime/lightning_version": pl.__version__,
        "runtime/hostname": platform.node(),
        "model/parameter_report": module.model.parameter_report(),
        "data/train_manifest": data.get("train_manifest"),
        "data/val_manifest": data.get("val_manifest"),
        "data/resolution": data.get("resolution"),
        "data/batch_size": data.get("batch_size"),
        "data/val_batch_size": data.get("val_batch_size"),
        "training/accelerator": training.get("accelerator"),
        "training/devices": training.get("devices"),
        "training/precision": training.get("precision"),
        "training/max_epochs": training.get("max_epochs"),
        "training/max_steps": training.get("max_steps"),
        "training/accumulate_grad_batches": training.get(
            "accumulate_grad_batches"
        ),
        "training/noise_scale": training.get("noise_scale", 1.0),
        "training/ema": training.get("ema", {}),
        "sampling/time_sampling": training.get("time_sampling", {}),
    }
    for key, value in tags.items():
        logger.experiment.set_tag(logger.run_id, key, _tag_value(value))


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    pl.seed_everything(config.get("seed", 1234), workers=True)

    data = config["data"]
    model_config = config["model"]
    training = config["training"]
    logger_config = training.get("logger", {})
    mlflow_run_id = args.mlflow_run_id or logger_config.get("run_id")
    # "high" runs FP32 matmuls on TF32 tensor cores. The model already runs in bf16
    # autocast, so in practice this speeds up Muon's FP32 Newton-Schulz iterations.
    if training.get("float32_matmul_precision") is not None:
        torch.set_float32_matmul_precision(training["float32_matmul_precision"])
    validation = config.get("validation", {})
    ema = training.get("ema") or {}
    time_sampling = training.get("time_sampling", {})
    edge_loss = training.get("edge_loss") or {}
    module = PMFColorizerModule(
        model=model_config,
        learning_rate=training["learning_rate"],
        weight_decay=training["weight_decay"],
        warmup_steps=training["warmup_steps"],
        max_steps=training.get("max_steps"),
        optimizer=training.get("optimizer", "muon"),
        adam_b2=training.get("adam_b2", 0.95),
        muon_distributed=training.get("muon_distributed", False),
        muon_ns_dtype=training.get("muon_ns_dtype", "float32"),
        lr_schedule=training.get("lr_schedule", "constant"),
        lr_cooldown=training.get("lr_cooldown"),
        auxiliary_weight=training["auxiliary_weight"],
        noise_scale=training.get("noise_scale", 1.0),
        norm_p=training.get("norm_p", 1.0),
        norm_eps=training.get("norm_eps", 0.01),
        time_p_mean=time_sampling.get("p_mean", 0.8),
        time_p_std=time_sampling.get("p_std", 0.8),
        time_data_proportion=time_sampling.get("data_proportion", 0.5),
        time_tr_uniform=time_sampling.get("tr_uniform", False),
        time_uniform_probability=time_sampling.get("uniform_probability", 0.1),
        split_diagonal_jvp=training.get("split_diagonal_jvp", False),
        split_jvp=training.get("split_jvp", False),
        sdpa_attention=training.get("sdpa_attention", False),
        random_seed=config.get("seed", 1234),
        fixed_validation_ids=validation.get("image_ids", []),
        validation_image_count=validation.get("image_count", 4),
        validation_sample_seeds=validation.get("sample_seeds"),
        ema_enabled=ema.get("enabled", True),
        ema_type=ema.get("type", "edm"),
        ema_half_lives_kimg=ema.get("half_lives_kimg", [500, 1000, 2000]),
        ema_decay=ema.get("decay", 0.9999),
        ema_update_after_step=ema.get("update_after_step", 0),
        ema_update_every=ema.get("update_every", 1),
        ema_use_for_validation=ema.get("use_for_validation", True),
        ema_validation_variant=ema.get("validation_variant"),
        lpips_enabled=training.get("perceptual", {}).get("lpips", {}).get("enabled", False),
        lpips_weight=training.get("perceptual", {}).get("lpips", {}).get("weight", 0.4),
        convnext_enabled=training.get("perceptual", {}).get("convnext", {}).get("enabled", False),
        convnext_weight=training.get("perceptual", {}).get("convnext", {}).get("weight", 0.1),
        perceptual_max_t=training.get("perceptual", {}).get("max_t", 0.8),
        perceptual_capacity=training.get("perceptual", {}).get("capacity"),
        perceptual_compile=training.get("perceptual", {}).get("compile", False),
        perceptual_channels_last=training.get("perceptual", {}).get("channels_last", False),
        repa_enabled=(training.get("repa") or {}).get("enabled", False),
        repa_encoder=(training.get("repa") or {}).get("encoder", "facebook/dinov3-vitb16-pretrain-lvd1689m"),
        repa_weight=(training.get("repa") or {}).get("weight", 0.5),
        repa_depth=(training.get("repa") or {}).get("depth", 5),
        repa_feature_dim=(training.get("repa") or {}).get("feature_dim", 768),
        repa_projector_dim=(training.get("repa") or {}).get("projector_dim", 2048),
        energy_score_weight=(training.get("energy_score") or {}).get("weight", 0.0)
            if (training.get("energy_score") or {}).get("enabled", False) else 0.0,
        energy_score_images=(training.get("energy_score") or {}).get("images", 16),
        energy_score_repulsion=(training.get("energy_score") or {}).get("repulsion", True),
        cfg_enabled=(training.get("cfg") or {}).get("enabled", False),
        cfg_max_scale=(training.get("cfg") or {}).get("max_scale", 7.0),
        cfg_dropout=(training.get("cfg") or {}).get("dropout", 0.1),
        cfg_mode=(training.get("cfg") or {}).get("mode", "null"),
        cfg_mask_ratio=tuple((training.get("cfg") or {}).get("mask_ratio", (0.25, 0.75))),
        cfg_apg_eta=(training.get("cfg") or {}).get("apg_eta"),
        cfg_interval=(training.get("cfg") or {}).get("interval", False),
        cfg_drop_diagonal=(training.get("cfg") or {}).get("drop_rows", "any") == "diagonal",
        edge_loss_enabled=edge_loss.get("enabled", False),
        edge_loss_weight=edge_loss.get("weight", 0.02),
        edge_boundary_boost=edge_loss.get("boundary_boost", 4.0),
        edge_tau=edge_loss.get("tau", 0.1),
        edge_max_t=edge_loss.get("max_t", 1.0),
        sample_dir=training.get("sample_dir", "qualitative"),
    )
    if args.init_from:
        saved = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if args.init_ema_variant:
            shadows = (saved.get("ema") or {}).get("shadows")
            if not shadows or args.init_ema_variant not in shadows:
                available = sorted(shadows) if shadows else []
                raise ValueError(
                    f"EMA variant {args.init_ema_variant!r} not in checkpoint; "
                    f"available: {available}"
                )
            model_state = shadows[args.init_ema_variant]
        else:
            model_state = {
                key.removeprefix("model."): value
                for key, value in saved["state_dict"].items()
                if key.startswith("model.")
            }
        # A CFG or semantic-input model may start from plain weights: only its new parameters
        # (omega embedder, null condition, semantic norm/projection) are then missing.
        missing, unexpected = module.model.load_state_dict(model_state, strict=False)
        allowed = ("omega_embedder.", "null_condition", "semantic_norm.", "semantic_proj.")
        if unexpected or any(not key.startswith(allowed) for key in missing):
            raise RuntimeError(f"--init-from mismatch: missing={missing} unexpected={unexpected}")
        if missing:
            print(f"--init-from: new parameters left at initialisation: {sorted(missing)}", flush=True)
    configure_model_compile(module, training)
    datamodule = PaletteDataModule(**data)
    checkpoint = ModelCheckpoint(
        dirpath=training.get("checkpoint_dir", "checkpoints"),
        filename="pmf-{epoch:04d}-{step:08d}",
        save_last=True,
        **checkpoint_callback_kwargs(training),
    )
    accelerator = training.get("accelerator", "auto")
    devices = training.get("devices", 1)
    if isinstance(devices, int):
        multi_device = devices == -1 or devices > 1
    else:
        multi_device = len(devices) > 1
    strategy = "ddp" if multi_device else "auto"
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        precision=training.get("precision", "bf16-mixed"),
        max_epochs=training["max_epochs"],
        max_steps=training.get("max_steps") or -1,
        accumulate_grad_batches=training.get("accumulate_grad_batches", 1),
        **validation_trainer_kwargs(training),
        **logging_trainer_kwargs(training),
        gradient_clip_val=training["gradient_clip_val"],
        # save_checkpoints: false is for benchmark jobs that must leave no files.
        callbacks=[*([checkpoint] if training.get("save_checkpoints", True) else []),
                   *profiler_callbacks(training)],
        enable_checkpointing=training.get("save_checkpoints", True),
        logger=build_logger(training, run_id=mlflow_run_id),
        sync_batchnorm=training.get("sync_batchnorm", False),
        use_distributed_sampler=True,
        # Forward-mode AD used by the pMF validation JVP is disabled by
        # torch.inference_mode; Lightning's no-grad validation is sufficient.
        inference_mode=False,
    )
    if trainer.logger is not None:
        if not mlflow_run_id or not isinstance(trainer.logger, MLFlowLogger):
            trainer.logger.log_hyperparams(config)
        if trainer.is_global_zero:
            log_mlflow_metadata(trainer.logger, config, module)
            if isinstance(trainer.logger, MLFlowLogger) and training.get("save_checkpoints", True):
                # For an automatic resume into the same MLflow run (pass it as --mlflow-run-id).
                run_file = Path(training.get("checkpoint_dir", "checkpoints")) / "mlflow_run_id"
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(trainer.logger.run_id + "\n")
    trainer.fit(module, datamodule=datamodule, ckpt_path=args.resume)
    if logger_config.get("synchronous") is False:
        mlflow.flush_async_logging()


if __name__ == "__main__":
    main()
