# Evaluation

Metrics used for the numbers in the main README: FID (pytorch-fid Inception features), LPIPS
(AlexNet), CIEDE2000 (ΔE00), PSNR, colorfulness (Hasler and Süsstrunk) and diversity (mean LPIPS
between samples of different seeds).

## ImageNet val5k

The protocol uses ImageNet validation images `ILSVRC2012_val_00000001` to `..._00005000`, each
center-cropped to a square and resized to 256×256 with OpenCV linear interpolation.

```bash
python -m eval.imagenet_val5k prepare --source /path/to/imagenet/val   # once
python -m eval.imagenet_val5k run --checkpoint weights/b-d-star --output runs/b-d-star --sample-seeds 1 2
```

`--checkpoint` is a released model directory (`config.json` + `model.safetensors`) or a Lightning
checkpoint (then add `--omega 2 --ema-variant 500`, or `--no-ema` for post-trained checkpoints).
FID and the other single-sample metrics use the first seed; diversity needs two or more seeds.

## Your own predictions

```bash
python -m eval --predictions preds/ --ground-truth gt/ --output report/ --device cuda
```

See `python -m eval --help` for the folder layouts (one image per file, one folder per seed,
or one folder per image).
