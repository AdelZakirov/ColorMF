"""Colorize images from the command line.

    colormf photo.jpg old/*.jpg --model b-d-star --samples 3 --output colorized/
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import MODELS, ColorMF


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="colormf", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="image files")
    parser.add_argument("--output", "-o", type=Path, default=Path("colorized"), help="output directory")
    parser.add_argument("--model", "-m", default="b-d-star",
                        help=f"one of {', '.join(MODELS)}, or a local model directory")
    parser.add_argument("--samples", "-n", type=int, default=1, help="colorizations per image")
    parser.add_argument("--seed", type=int, default=0, help="first noise seed")
    parser.add_argument("--omega", type=float, help="guidance scale (default: the model's, 2)")
    parser.add_argument("--ag-weight", type=float, help="autoguidance weight, b-d-star only (default 2)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args(argv)

    model = ColorMF.from_pretrained(args.model, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        images = model.colorize(path, num_samples=args.samples, seed=args.seed, omega=args.omega,
                                ag_weight=args.ag_weight)
        for index, image in enumerate(images):
            suffix = f"_seed{args.seed + index}" if args.samples > 1 else ""
            target = args.output / f"{path.stem}{suffix}.png"
            image.save(target)
            print(target)


if __name__ == "__main__":
    main()
