"""REPA: align intermediate generator tokens with a frozen self-supervised encoder.

Yu et al. 2024, "Representation Alignment for Generation". Tokens after the
first ``depth`` shared blocks go through a trainable MLP projector and are
pulled towards the patch features of the clean RGB image under a frozen
encoder (DINOv3 ViT-B/16 by default). Training only: neither the encoder nor
the projector is part of the inference model.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

DEFAULT_ENCODER = "facebook/dinov3-vitb16-pretrain-lvd1689m"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def repa_projector(hidden_size: int, feature_dim: int, projector_dim: int = 2048) -> nn.Module:
    """Three-layer SiLU MLP, as in REPA."""
    return nn.Sequential(
        nn.Linear(hidden_size, projector_dim), nn.SiLU(),
        nn.Linear(projector_dim, projector_dim), nn.SiLU(),
        nn.Linear(projector_dim, feature_dim),
    )


def alignment_loss(projected: Tensor, target: Tensor) -> Tensor:
    """Per-example ``1 - cos`` averaged over tokens; ``[B, N, C]`` inputs."""
    if projected.shape != target.shape:
        raise ValueError(f"REPA token shapes differ: {tuple(projected.shape)} vs {tuple(target.shape)}")
    cosine = F.cosine_similarity(projected.float(), target.float(), dim=-1)
    return (1.0 - cosine).mean(dim=1)


class RepaEncoder:
    """Frozen patch-feature extractor; RGB in [0, 1] -> ``[B, N, C]`` patch tokens.

    Not an ``nn.Module`` attribute of the LightningModule, so it is never saved,
    wrapped by DDP or seen by the optimizer.
    """

    def __init__(self, name: str = DEFAULT_ENCODER, network: Optional[nn.Module] = None,
                 prefix_tokens: Optional[int] = None):
        if network is None:
            from transformers import AutoModel
            try:  # compute nodes may have no internet access
                network = AutoModel.from_pretrained(name, local_files_only=True)
            except OSError:
                network = AutoModel.from_pretrained(name)
        config = getattr(network, "config", None)
        if prefix_tokens is None:
            prefix_tokens = 1 + int(getattr(config, "num_register_tokens", 0) or 0)
        self.network = network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        self.prefix_tokens = prefix_tokens
        self.feature_dim = int(getattr(config, "hidden_size", 0) or 0)
        self.mean = torch.tensor(_IMAGENET_MEAN).reshape(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD).reshape(1, 3, 1, 1)

    def to(self, device: torch.device) -> "RepaEncoder":
        self.network.to(device)
        self.mean, self.std = self.mean.to(device), self.std.to(device)
        return self

    @torch.no_grad()
    def __call__(self, rgb: Tensor, bool_masked_pos: Optional[Tensor] = None) -> Tensor:
        """``bool_masked_pos`` [B, N] (True = hidden) replaces those patches by the encoder's own
        mask token before attention (DINOv2/v3 were trained this way, iBOT)."""
        pixels = (rgb.float().clamp(0, 1) - self.mean) / self.std
        if bool_masked_pos is None:
            output = self.network(pixel_values=pixels)
        else:
            output = self.network(pixel_values=pixels, bool_masked_pos=bool_masked_pos)
        tokens = getattr(output, "last_hidden_state", output)
        return tokens[:, self.prefix_tokens:]
