"""Distil autoguidance into the final model (colormf/agdistill.py).

    python posttrain_agdistill.py --config configs/agdistill/b16_dinov3_cfg.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from colormf.agdistill import AutoguidanceDistillModule, load_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    pl.seed_everything(config["seed"], workers=True)
    torch.set_float32_matmul_precision("high")
    source, metadata = load_weights(config["distill"], "strong")
    module = AutoguidanceDistillModule(config, metadata["model"], metadata["noise_scale"])
    module.initialize(source)
    del source
    training = config["training"]
    checkpoint = ModelCheckpoint(dirpath=training["checkpoint_dir"], filename="agd-{step:06d}",
                                 every_n_train_steps=training["checkpoint_every_n_steps"],
                                 save_top_k=-1, save_last=True)
    trainer = pl.Trainer(accelerator="gpu", devices=training.get("devices", 1),
                         precision=training["precision"], max_steps=training["max_steps"],
                         log_every_n_steps=training["log_every_n_steps"], gradient_clip_val=1.0,
                         logger=CSVLogger(training["log_dir"], name="agdistill"),
                         callbacks=[checkpoint, LearningRateMonitor("step")], benchmark=True)
    trainer.fit(module, ckpt_path=args.resume)


if __name__ == "__main__":
    main()
