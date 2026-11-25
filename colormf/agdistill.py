"""Autoguidance distilled into one pass.

The student is the final model with one extra input, the autoguidance weight w (zero-initialised
embedder, model.autoguidance_input). Its one-step output regresses onto plain autoguidance of
two frozen teachers on the same noise and L:

    u_target = u_weak + w (u_strong(omega) - u_weak),   t = 1, r = 0

w ~ log-uniform [1, w_max] (a share p_one exactly 1, so the base model is kept) and
omega ~ log-uniform [1, omega_max]. Only L is needed, no colour targets; there is no JVP.
The v head, the null token and the CFG interval inputs are frozen (unused by the one-step
sampler). Checkpoints hold raw student weights in the format eval.checkpoint.load_model reads
(``--no-ema``).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from .data import PaletteDataset
from .model import PixelMeanFlowB


def load_weights(distill: dict, role: str):
    """Teacher weights: EMA variant ``<role>_ema`` (default "500"); null means raw weights
    (FD post-trained checkpoints have no EMA)."""
    from eval.checkpoint import load_model
    variant = distill.get(f"{role}_ema", "500")
    return load_model(Path(distill[role]), use_ema=variant is not None, ema_variant=variant)


def load_teacher(distill: dict, role: str, device) -> PixelMeanFlowB:
    model, _ = load_weights(distill, role)
    return model.to(device).eval().requires_grad_(False)


class AutoguidanceDistillModule(pl.LightningModule):
    def __init__(self, config: dict, architecture: dict, noise_scale: float):
        super().__init__()
        student_architecture = {**architecture, "autoguidance_input": True}
        self.save_hyperparameters({"config": config, "model": student_architecture,
                                   "noise_scale": noise_scale})
        self.config, self.noise_scale = config, float(noise_scale)
        self.model = PixelMeanFlowB(**student_architecture)
        for name, parameter in self.model.named_parameters():
            if name.startswith("v_") or name == "null_condition" or name.startswith("t_m"):
                parameter.requires_grad_(False)
        object.__setattr__(self, "strong", None)
        object.__setattr__(self, "weak", None)

    def initialize(self, source: PixelMeanFlowB) -> None:
        missing, unexpected = self.model.load_state_dict(source.state_dict(), strict=False)
        if unexpected or any(not key.startswith("ag_embedder.") for key in missing):
            raise ValueError(f"student/source mismatch: missing={missing} unexpected={unexpected}")

    def on_fit_start(self) -> None:
        distill = self.config["distill"]
        object.__setattr__(self, "strong", load_teacher(distill, "strong", self.device))
        object.__setattr__(self, "weak", load_teacher(distill, "weak", self.device))

    def train_dataloader(self):
        data = self.config["data"]
        dataset = PaletteDataset(manifest=data["train_manifest"], size=tuple(data["resolution"]),
                                 train=True, horizontal_flip=True)
        return DataLoader(dataset, batch_size=data["batch_size"], shuffle=True, drop_last=True,
                          num_workers=data["num_workers"], pin_memory=True, persistent_workers=True)

    def _log_uniform(self, n: int, high: float) -> torch.Tensor:
        return torch.exp(torch.rand(n, device=self.device) * math.log(high))

    def training_step(self, batch, batch_idx):
        distill = self.config["distill"]
        L = batch["L"]
        n = L.shape[0]
        omega = self._log_uniform(n, distill["omega_max"])
        w = self._log_uniform(n, distill["w_max"])
        w = torch.where(torch.rand(n, device=self.device) < distill["p_one"], torch.ones_like(w), w)
        z = self.noise_scale * torch.randn(n, 2, *L.shape[-2:], device=self.device)
        t, r = torch.ones(n, device=self.device), torch.zeros(n, device=self.device)
        with torch.no_grad():
            semantic = self.model.semantic_features(L) if self.model.semantic_dim else None
            extra = {} if semantic is None else {"semantic": semantic}
            u_strong, _ = self.strong(z, L, r, t, return_velocity=False, omega=omega, **extra)
            u_weak, _ = self.weak(z, L, r, t, return_velocity=False, **extra)
            target = u_weak.float() + w[:, None, None, None] * (u_strong.float() - u_weak.float())
        u, _ = self.model(z, L, r, t, return_velocity=False, omega=omega, ag_weight=w, **extra)
        loss = torch.mean((u.float() - target) ** 2)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/target_gap", torch.mean((u_strong.float() - target) ** 2))
        return loss

    def configure_optimizers(self):
        training = self.config["training"]
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=training["learning_rate"], weight_decay=0.0,
                                      betas=(0.9, 0.95))
        warmup, total = training["warmup_steps"], training["max_steps"]

        def schedule(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, schedule),
                                 "interval": "step"}}
