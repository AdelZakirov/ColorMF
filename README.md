<div align="center">

# ColorMF

**One step, many colors: one-step stochastic image colorization with conditional pixel mean flows**

[Paper (arXiv:2612.46793)](https://arxiv.org/abs/2612.46793) · [Models on Hugging Face](https://huggingface.co/AdelZakirov/ColorMF) · PyTorch · MIT code, CC BY-NC 4.0 weights

</div>

![One forward pass, several plausible colorizations](assets/teaser.jpg)

*Same gray image, different seeds, different colors (hand-picked examples). Left: ImageNet val
images, three seeds of ColorMF-B+D (`ω = 2`) next to DDColor, which always gives the same answer.
Right: real black-and-white press photos from 1940 and earlier (Finna-JOKA, CC BY 4.0), where nobody
knows the true colors, and one sample of ColorMF-B+D★. DDColor leaves the first two gray; it does
that to 40% of this collection.*

A gray photo can be colored in many ways: the car could be red, could be blue. ColorMF gives you
one of them per noise seed, in **a single forward pass**, so it is about as fast as a regular
deterministic colorizer. Inside is a conditional [pixel mean-flow](https://arxiv.org/abs/2601.22158)
transformer: it takes the CIELAB lightness `L` plus Gaussian noise and predicts the two color
channels `a*b*`. It is trained from scratch on ImageNet-1k, with no VAE, no text-to-image model and
no teacher. The `-D` models also look at frozen [DINOv3](https://github.com/facebookresearch/dinov3)
features of the gray image. The lightness of the output is the lightness of the input, so only the
color changes.

## Install

```bash
git clone https://github.com/AdelZakirov/ColorMF.git
cd ColorMF
pip install -e .            # inference only
pip install -e ".[train]"   # + training, post-training and evaluation
```

If pip picks the wrong PyTorch for your CUDA, install the right one first
([pytorch.org](https://pytorch.org/get-started/locally/)). CPU works too, just slower.

### DINOv3 license

`b-d`, `l-d`, `b-d-star`, `best-overall-256` and `best-overall-512` download the DINOv3 encoder
from the Hugging Face Hub, and Meta ships it under its own license. Accept it on the
[ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) page (for `b-d`,
`b-d-star` and `best-overall-256`) or the [ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
page (for `l-d` and `best-overall-512`), then log in once:

```bash
hf auth login
```

`tiny`, `s`, `b` and `l` need neither.

## Usage

### Python

```python
from colormf import ColorMF

model = ColorMF.from_pretrained("b-d-star")    # downloads the weights from the Hub, uses CUDA if available

# Three colorizations of one photograph, one forward pass each, at the photo's full resolution.
images = model.colorize("examples/images/loc_8c26563.jpg", num_samples=3)
for seed, image in enumerate(images):
    image.save(f"colorized_seed{seed}.png")

# The same seed always gives the same colors.
image = model.colorize("photo.jpg", seed=7)[0]

# Lower guidance gives more varied, more saturated colors; higher gives paler, more conservative ones.
image = model.colorize("photo.jpg", omega=1.5)[0]
```

`colorize` takes a file path, a PIL image or a NumPy array, gray or color (color is turned into
lightness first). The network itself works at 256×256 (`best-overall-512` at 512×512). The whole
picture is resized to that size without cropping, and the predicted `a*b*` is resized back and put
on the lightness of your original. So you get the input's size and detail back.

### Command line

```bash
colormf old_photo.jpg more/*.jpg --samples 3 --output colorized/
colormf portrait.png --model b --seed 3 --device cpu
```

### Example script

```bash
python examples/colorize.py              # ColorMF-B+D★, seeds 0-2, writes examples/output/grid.jpg
python examples/colorize.py --model b    # no DINOv3 license needed
python examples/colorize.py --model best-overall-512 \
    --seeds-file examples/images/seeds_best_overall_512.json   # the grid below
```

The last command makes the grid below: the input and three colorizations by `best-overall-512`.
The seeds are in `examples/images/seeds_best_overall_512.json`. Photos are from Finna-JOKA (CC BY 4.0) and the
Library of Congress (no known restrictions), details in [examples/images](examples/images/README.md).

![Output of examples/colorize.py with best-overall-512](assets/examples_grid.jpg)

## Models

All of them are trained for 500 epochs on ImageNet-1k at 256×256. Metrics are on ImageNet val
images 1-5000 (center crop, 256×256), first noise seed, guidance `ω = 2`. FD<sub>CLIP</sub> is the
Fréchet distance in CLIP features, ΔE00 the CIEDE2000 color error, CF the colorfulness (ground truth
has 38.5), and diversity the LPIPS between two seeds. Time is per image on one RTX 4090.

| name | model | parameters | encoder | ms | FID ↓ | FD<sub>CLIP</sub> ↓ | LPIPS ↓ | ΔE00 ↓ | CF | diversity |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `tiny` | ColorMF-Tiny | 4M | – | 0.1 | 12.20 | 13.82 | 0.208 | 13.18 | 28.3 | 0.179 |
| `s` | ColorMF-S | 22M | – | 0.5 | 8.78 | 9.26 | 0.190 | 12.55 | 30.6 | 0.171 |
| `b` | ColorMF-B | 116M | – | 1.9 | 6.70 | 7.61 | 0.166 | 11.57 | 28.9 | 0.126 |
| `l` | ColorMF-L | 406M | – | 6.0 | 6.38 | 6.75 | 0.160 | 11.33 | 30.7 | 0.104 |
| `b-d` | ColorMF-B+D | 116M | DINOv3 ViT-B/16 | 2.5 | 5.32 | 6.09 | 0.148 | 10.66 | 29.5 | 0.106 |
| `b-d-star` | ColorMF-B+D★ | 116M | DINOv3 ViT-B/16 | 2.5 | 5.14 | 6.28 | 0.149 | 10.30 | 37.0 | 0.088 |
| `l-d` | ColorMF-L+D | 406M | DINOv3 ViT-L/16 | 7.8 | 4.98 | 5.76 | 0.142 | 10.57 | 30.5 | 0.090 |

Parameters count only what runs at inference: not the frozen encoder, and not the auxiliary head
used in training (the released files still have it). ColorMF-B+D★ is B+D after Fréchet-distance
post-training and distilled autoguidance (`ag_weight = 2`). Still one pass per sample, and the most
saturated colors of all the models. In 3867 blind pairwise comparisons people picked it over DDColor
55% of the time. ColorMF-L+D has the best FID and FD<sub>CLIP</sub>.

Which one to take:

- `b-d-star` for photos. It is the default, and the one people rated in the study.
- `l-d` for the most accurate colors, if 3× slower is fine.
- `b` if you can't accept the DINOv3 license or want nothing pretrained inside.
- `tiny` and `s` for quick experiments and CPU.
- `best-overall-256` or `best-overall-512` for real old photos (next section).

### Best Overall models for old photographs

These two are made for real old black-and-white photos, the ones with scratches, dust and fading.
What they got on top of the models above:

- Much more data: about 15M unique images after filtering, roughly 12× ImageNet-1k (ImageNet-21k
  minus the ImageNet-1k val images, Open Images, PASS, LAION, COYO and a few smaller photo
  collections).
- Historical color photos in training, cleaned of color casts, fading and toned monochrome prints.
- Aged inputs: the gray input is aged on the fly (orthochromatic film response, faded tones, uneven
  exposure and vignetting, blur, paper texture, scratches and dust, grain, JPEG artifacts, borders
  and tilt).
- A last fine-tune on historical color photos with a weak adversarial loss and a penalty on an
  overall color cast.

| name | base model | input | parameters | encoder | strong side |
|---|---|---|---:|---|---|
| `best-overall-256` | ColorMF-B+D | 256×256 | 116M | DINOv3 ViT-B/16 | fewest overall color casts on old photos |
| `best-overall-512` | ColorMF-L+D | 512×512 | 407M | DINOv3 ViT-L/16 | finer colour details |

`best-overall-512` also got a fine-tune at 512×512 on 2.6M photos with a short side of at least
512 px plus 10.5k historical color photos. The training code for these two is not in this repo.

## Training

Training reads a manifest: a text file with one image path per line, absolute or relative to the
manifest. Put the ImageNet-1k train images into `data/imagenet/train_256.txt` and run the command
below. Any image size is fine, the loader resizes and center-crops to 256×256; keeping them
pre-resized to a short side of 256 just makes loading faster.

```bash
python train.py --config configs/colormf_b_d.yaml
```

The configs in `configs/` are exactly the ones behind the released models: Muon with learning rate
1e-3, global batch 256, bf16, 500 epochs with linear learning-rate decay over the last 50, and EDM2
power-function EMA (`ema_500` is the one evaluated). ColorMF-B takes 6.5 days on four H200s. Set
`training.devices` and `data.batch_size` (per GPU) for your machine so that their product stays 256.
The guidance branch (masked luminance, `training.cfg`) lives in the same network, so sampling is
still one pass.

ColorMF-B+D★ is ColorMF-B+D plus two post-training stages:

```bash
python scripts/compute_fd_stats.py --config configs/posttrain_fd_b_d.yaml   # real / generated statistics
python posttrain_fd.py --config configs/posttrain_fd_b_d.yaml               # Fréchet-distance post-training, use step 25000
python posttrain_agdistill.py --config configs/posttrain_agdistill_b_d_star.yaml  # distilled autoguidance
```

`scripts/export_release.py` turns a Lightning checkpoint into the release format
(`config.json` + `model.safetensors`).

## Evaluation

```bash
# Once: decode and center-crop ImageNet val images 1-5000, compute FID reference statistics.
python -m eval.imagenet_val5k prepare --source /path/to/imagenet/val
# Any released model (a local directory, e.g. from `hf download AdelZakirov/ColorMF --local-dir weights`),
# with the paper's settings stored in its config.json:
python -m eval.imagenet_val5k run --checkpoint weights/b-d-star --output runs/b-d-star --sample-seeds 1 2
```

You get FID, LPIPS, ΔE00, PSNR, colorfulness and diversity. For a Lightning checkpoint also pass
`--omega 2` and `--ema-variant 500`.

## Repository

```
colormf/            model, CIELAB helpers, the ColorMF inference API and CLI, training modules
train.py            training (PyTorch Lightning, DDP)
posttrain_fd.py     Fréchet-distance post-training
posttrain_agdistill.py  distillation of autoguidance into one pass
configs/            configs of the released models
eval/               metrics and the ImageNet val5k protocol
examples/           example script and photographs
third_party/fd_loss Fréchet-distance loss (MIT, see its UPSTREAM.md)
tests/              unit tests (pytest)
```

## Citation

```bibtex
@misc{zakirov2026colormf,
  title         = {One Step, Many Colors: Pixel Mean Flows for Diverse Image Colorization},
  author        = {Adel Zakirov},
  year          = {2026},
  eprint        = {2612.46793},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.46793}
}
```

## Acknowledgements

ColorMF builds on [Pixel MeanFlow](https://github.com/Lyy-iiis/pMF) and
[MeanFlow](https://arxiv.org/abs/2505.13447), uses [DINOv3](https://github.com/facebookresearch/dinov3)
features, the [FD loss](third_party/fd_loss/UPSTREAM.md) for post-training and
[Muon](https://github.com/KellerJordan/Muon) as the optimizer. The example photos come from the
Journalistic Picture Archive (JOKA) of the Finnish Heritage Agency via [Finna](https://www.finna.fi)
(CC BY 4.0) and from the Library of Congress; see [examples/images/README.md](examples/images/README.md).

## License

Code: [MIT](LICENSE). Weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
because they are trained on ImageNet, and its terms allow only non-commercial research use. The
`-d` models also depend on DINOv3, which has its own license.
