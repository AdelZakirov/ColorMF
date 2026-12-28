"""Colorize photographs with a released ColorMF model.

    from colormf import ColorMF

    model = ColorMF.from_pretrained("b-d-star")          # downloads from the Hugging Face Hub
    images = model.colorize("photo.jpg", num_samples=3)  # three colorizations, PIL images

The model works at 256x256. The whole photograph is resized to 256x256 (no crop), the predicted
a*b* channels are resized back to the original size and combined with the original lightness, so
the output keeps the full resolution and detail of the input.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .lab import denormalize_ab, rgb_to_lab
from .model import PixelMeanFlowB

REPO_ID = "AdelZakirov/ColorMF"
MODELS = ("tiny", "s", "b", "l", "b-d", "l-d", "b-d-star", "best-overall-256", "best-overall-512")
ImageInput = Union[str, Path, Image.Image, np.ndarray]


def _load_rgb(image: ImageInput) -> np.ndarray:
    """RGB uint8 [H, W, 3] from a path, a PIL image or an array (gray or RGB)."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"expected a gray or RGB image, got shape {image.shape}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        scale = 255.0 if image.max() <= 1.0 else 1.0
        image = np.clip(np.rint(image.astype(np.float32) * scale), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


class ColorMF:
    """A one-step stochastic colorizer: every seed gives a different plausible colorization."""

    def __init__(self, model: PixelMeanFlowB, config: dict, device: Union[str, torch.device]):
        self.model = model.to(device).eval().requires_grad_(False)
        self.config = config
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(cls, name_or_path: str = "b-d-star", *, repo_id: str = REPO_ID,
                        revision: Optional[str] = None,
                        device: Optional[Union[str, torch.device]] = None) -> "ColorMF":
        """Load a released model by name (``tiny``, ``s``, ``b``, ``l``, ``b-d``, ``l-d``,
        ``b-d-star``, ``best-overall-256``, ``best-overall-512``) from the Hub, or from a local directory with ``config.json`` and
        ``model.safetensors``.

        The ``-d`` models read features of a frozen DINOv3 encoder, which the Hub serves under
        Meta's DINOv3 license: accept it on the encoder's model page and log in with
        ``hf auth login`` before the first use.
        """
        from safetensors.torch import load_file

        local = Path(name_or_path)
        if (local / "config.json").is_file():
            config_path, weights_path = local / "config.json", local / "model.safetensors"
        else:
            if name_or_path not in MODELS:
                raise ValueError(f"unknown model {name_or_path!r}; choose from {MODELS} or a local directory")
            from huggingface_hub import hf_hub_download

            config_path, weights_path = (
                Path(hf_hub_download(repo_id, f"{name_or_path}/{file}", revision=revision))
                for file in ("config.json", "model.safetensors"))
        config = json.loads(config_path.read_text())
        model = PixelMeanFlowB(**config["architecture"])
        model.load_state_dict(load_file(str(weights_path)), strict=True)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(model, config, device)

    @property
    def resolution(self) -> tuple[int, int]:
        return tuple(self.model.resolution)

    @torch.no_grad()
    def colorize(self, image: ImageInput, *, num_samples: int = 1, seed: int = 0,
                 seeds: Optional[Sequence[int]] = None, omega: Optional[float] = None,
                 ag_weight: Optional[float] = None) -> list[Image.Image]:
        """Colorize one image; returns ``num_samples`` PIL images (seeds ``seed, seed+1, ...``,
        or the given ``seeds``) at the input's size.

        ``omega`` (guidance scale) and ``ag_weight`` (distilled autoguidance weight, ``b-d-star``
        only) default to the values used in the paper (``omega=2``, ``ag_weight=2``). Lower
        ``omega`` gives more varied, higher more conservative colors.
        """
        seeds = list(seeds) if seeds is not None else [seed + i for i in range(num_samples)]
        if not seeds:
            raise ValueError("need at least one seed")
        rgb = _load_rgb(image)
        height, width = rgb.shape[:2]
        # Original lightness, in OpenCV float Lab (L in [0, 100]).
        original_L = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[..., :1]
        size = self.resolution
        small = cv2.resize(rgb, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        L = rgb_to_lab(small)[0][None].to(self.device)
        omega = self.config.get("omega") if omega is None else omega
        if ag_weight is None:
            ag_weight = self.config.get("ag_weight")
        elif not self.model.autoguidance_input:
            raise ValueError("ag_weight needs the b-d-star model")
        guidance = {"omega": omega}
        if ag_weight is not None:
            guidance["ag_weight"] = ag_weight
        ab = self.model.sample(L, seeds=seeds, image_ids=["image"],
                               noise_scale=self.config.get("noise_scale", 1.0), **guidance)
        ab = denormalize_ab(ab.float())
        ab = F.interpolate(ab, size=(height, width), mode="bilinear", align_corners=False)
        outputs = []
        for item in ab.cpu().numpy().transpose(0, 2, 3, 1):
            lab = np.concatenate((original_L, item), axis=-1)
            out = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
            outputs.append(Image.fromarray(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)))
        return outputs
