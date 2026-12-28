"""Colorize the example photographs with three noise seeds each and save a comparison grid.

    python examples/colorize.py                      # ColorMF-B+D*, needs DINOv3 access (see README)
    python examples/colorize.py --model b            # no pretrained encoder, no license step

    # The grid in the README: Best Overall 512, chosen seeds per photo
    python examples/colorize.py --model best-overall-512 --seeds-file examples/images/seeds_best_overall_512.json
"""
from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--seeds-file", type=Path,
                        help="JSON {file name: [seeds]}: these photos in this order, with these seeds")
    args = parser.parse_args()
    if args.seeds_file:
        chosen = json.loads(args.seeds_file.read_text())
        jobs = [(HERE / "images" / name, list(seeds)) for name, seeds in chosen.items()]
    else:
        jobs = [(path, list(range(args.samples))) for path in sorted((HERE / "images").glob("*.jpg"))]
    columns = 1 + max(len(seeds) for _, seeds in jobs)

    model = ColorMF.from_pretrained(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path, seeds in jobs:
        gray = Image.open(path).convert("RGB")
        colorized = model.colorize(gray, seeds=seeds)  # one forward pass per seed
        for seed, image in zip(seeds, colorized):
            image.save(args.output / f"{path.stem}_seed{seed}.png")
        rows.append([gray, *colorized])
        print(f"{path.name}: {len(colorized)} colorizations")

    # Grid: input, then one column per seed; square center crops of the full-resolution outputs.
    cell, gap = 320, 4
    grid = Image.new("RGB", (columns * (cell + gap) - gap, len(rows) * (cell + gap) - gap), "white")
    for y, row in enumerate(rows):
        for x, image in enumerate(row):
            grid.paste(ImageOps.fit(image, (cell, cell), Image.Resampling.LANCZOS),
                       (x * (cell + gap), y * (cell + gap)))
    grid.save(args.output / "grid.jpg", quality=90)
    print(f"Saved {args.output / 'grid.jpg'}")


if __name__ == "__main__":
    main()
