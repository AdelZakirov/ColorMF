"""Export a Lightning checkpoint to the released format: config.json + model.safetensors.

    python scripts/export_release.py --checkpoint checkpoints/colormf_b_d/pmf-epoch=0499-step=02187000.ckpt \
        --ema-variant 500 --name ColorMF-B+D --out weights/b-d
    python scripts/export_release.py --checkpoint checkpoints/agdistill/last.ckpt --raw \
        --ag-weight 2 --name ColorMF-B+D* --out weights/b-d-star

The result loads with ``ColorMF.from_pretrained("weights/b-d")`` and
``python -m eval.imagenet_val5k run --checkpoint weights/b-d``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colormf.model import PixelMeanFlowB  # noqa: E402


def export(checkpoint_path: Path, out: Path, *, name: str, ema_variant: str | None,
           omega: float | None, ag_weight: float | None) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    hyper = checkpoint.get("hyper_parameters", {})
    architecture = dict(hyper["model"])
    if architecture.get("semantic"):  # torch.compile of the encoder was a training speed-up
        architecture["semantic"] = {**architecture["semantic"], "compile": False}
    if ema_variant is not None:
        state = checkpoint["ema"]["shadows"][ema_variant]
    else:
        state = checkpoint["state_dict"]
        state = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
    model = PixelMeanFlowB(**architecture)
    model.load_state_dict(state, strict=True)  # checks the weights before writing anything
    tensors = {k: v.detach().to(torch.float32).contiguous().clone() for k, v in model.state_dict().items()}
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    config = {
        "name": name,
        "architecture": architecture,
        "noise_scale": float(hyper.get("noise_scale", 1.0)),
        "omega": omega,
        "ag_weight": ag_weight,
        "resolution": list(model.resolution),
        "semantic_encoder": model.semantic_encoder_name,
        "parameters": sum(t.numel() for t in tensors.values()),
        "source": {"epoch": checkpoint.get("epoch"), "global_step": checkpoint.get("global_step"),
                   "weights": f"ema_{ema_variant}" if ema_variant else "raw"},
        "inference_parameters": model.parameter_report()["inference_required_parameters"],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="ColorMF")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--ema-variant", help="EMA half-life in kimg, e.g. 500")
    weights.add_argument("--raw", action="store_true", help="raw weights (post-trained checkpoints)")
    parser.add_argument("--omega", type=float, default=2.0, help="default guidance scale")
    parser.add_argument("--ag-weight", type=float, help="default autoguidance weight (distilled models)")
    args = parser.parse_args()
    config = export(args.checkpoint, args.out, name=args.name, ema_variant=args.ema_variant,
                    omega=args.omega, ag_weight=args.ag_weight)
    print(f"{args.out}: {config['inference_parameters'] / 1e6:.1f}M inference parameters, "
          f"step {config['source']['global_step']}")


if __name__ == "__main__":
    main()
