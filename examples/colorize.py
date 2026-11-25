"""Colorize the example photographs with three noise seeds each and save a comparison grid.

    python examples/colorize.py                      # ColorMF-B+D*, needs DINOv3 access (see README)
    python examples/colorize.py --model b            # no pretrained encoder, no license step
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageOps

from colormf import ColorMF

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="b-d-star")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    args = parser.parse_args()

    model = ColorMF.from_pretrained(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((HERE / "images").glob("*.jpg")):
        gray = Image.open(path).convert("RGB")
        colorized = model.colorize(gray, num_samples=args.samples)  # one forward pass per seed
        for seed, image in enumerate(colorized):
            image.save(args.output / f"{path.stem}_seed{seed}.png")
        rows.append([gray, *colorized])
        print(f"{path.name}: {len(colorized)} colorizations")

    # Grid: input, then one column per seed; square center crops of the full-resolution outputs.
    cell, gap = 320, 4
    columns = 1 + args.samples
    grid = Image.new("RGB", (columns * (cell + gap) - gap, len(rows) * (cell + gap) - gap), "white")
    for y, row in enumerate(rows):
        for x, image in enumerate(row):
            grid.paste(ImageOps.fit(image, (cell, cell), Image.Resampling.LANCZOS),
                       (x * (cell + gap), y * (cell + gap)))
    grid.save(args.output / "grid.jpg", quality=90)
    print(f"Saved {args.output / 'grid.jpg'}")


if __name__ == "__main__":
    main()
