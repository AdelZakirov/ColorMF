<div align="center">

# ColorMF

**One step, many colors: one-step stochastic image colorization with conditional pixel mean flows**

[Models on Hugging Face](https://huggingface.co/AdelZakirov/ColorMF) · PyTorch · MIT code, CC BY-NC 4.0 weights

</div>

![One forward pass, several plausible colorizations](assets/teaser.jpg)

*One forward pass, several plausible colorizations (selected examples). Left: ImageNet validation
images and three noise seeds of ColorMF-B+D (`ω = 2`), compared with DDColor, which always gives
the same answer. Right: genuine black-and-white press photographs from 1940 and earlier
(Finna-JOKA, CC BY 4.0), for which no ground truth exists, and one sample of ColorMF-B+D★. On the
first two DDColor leaves the photograph gray, as it does for 40% of this collection.*

A gray image can be colored in many plausible ways: a car may be red or blue. ColorMF is a
generative colorizer that samples one colorization per noise seed in **a single forward pass**,
so it runs about as fast as a deterministic regressor. It is a conditional
[pixel mean-flow](https://arxiv.org/abs/2601.22158) transformer that maps the CIELAB lightness
`L` and Gaussian noise to the two chroma channels `a*b*`. The generator is trained from scratch
on ImageNet-1k, with no VAE, no text-to-image prior and no teacher. The `-D` variants also read
frozen [DINOv3](https://github.com/facebookresearch/dinov3) features of the gray image. Because
the output lightness is the input lightness, the model changes only the color.

## Install

```bash
git clone https://github.com/AdelZakirov/ColorMF.git
cd ColorMF
pip install -e .            # inference only
pip install -e ".[train]"   # + training, post-training and evaluation
```

Install a PyTorch build for your CUDA version first if pip would not pick one
([pytorch.org](https://pytorch.org/get-started/locally/)). The models also run on CPU, only slower.

**DINOv3 access (models `b-d`, `l-d`, `b-d-star`, `best-overall-256`, `best-overall-512`).** These models load the DINOv3 encoder from
the Hugging Face Hub, where it is distributed under Meta's DINOv3 license. Accept the license on
the page of [ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) (for `b-d`,
`b-d-star` and `best-overall-256`) or [ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
(for `l-d` and `best-overall-512`), then log in once:

```bash
hf auth login
```

The models `tiny`, `s`, `b` and `l` need neither the license nor the login.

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

`colorize` accepts a file path, a PIL image or a NumPy array, in gray or in color (a color
input is converted to its lightness first). The model works at 256×256 (`best-overall-512` at
512×512): the whole picture is resized to that size without cropping, the predicted `a*b*` channels are resized back, and they are
combined with the lightness of the original image. The output therefore keeps the input's size
and detail.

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

The last command produces this grid: the input, then three colorizations by `best-overall-512`.
For each photo the seeds were chosen among 16 as the three most different colorizations (for the
children, by hand among 64: a red, a green and a blue shirt); `examples/images/seeds_best_overall_512.json`
lists them. Photographs from
Finna-JOKA (CC BY 4.0) and the Library of Congress (no known restrictions); see
[examples/images](examples/images/README.md).

![Output of examples/colorize.py with best-overall-512](assets/examples_grid.jpg)

## Models

All models were trained for 500 epochs on ImageNet-1k at 256×256. The metrics are on ImageNet val
images 1–5000 (center crop, 256×256), first noise seed, guidance `ω = 2`. FD<sub>CLIP</sub> is
the Fréchet distance in CLIP features, ΔE00 is the CIEDE2000 color error, CF is the colorfulness
(38.5 for the ground truth), and diversity is the LPIPS between two seeds. Time is per image on
one RTX 4090.

| name | model | parameters | encoder | ms | FID ↓ | FD<sub>CLIP</sub> ↓ | LPIPS ↓ | ΔE00 ↓ | CF | diversity |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `tiny` | ColorMF-Tiny | 4M | – | 0.1 | 12.20 | 13.82 | 0.208 | 13.18 | 28.3 | 0.179 |
| `s` | ColorMF-S | 22M | – | 0.5 | 8.78 | 9.26 | 0.190 | 12.55 | 30.6 | 0.171 |
| `b` | ColorMF-B | 116M | – | 1.9 | 6.70 | 7.61 | 0.166 | 11.57 | 28.9 | 0.126 |
| `l` | ColorMF-L | 406M | – | 6.0 | 6.38 | 6.75 | 0.160 | 11.33 | 30.7 | 0.104 |
| `b-d` | ColorMF-B+D | 116M | DINOv3 ViT-B/16 | 2.5 | 5.32 | 6.09 | 0.148 | 10.66 | 29.5 | 0.106 |
| `b-d-star` | ColorMF-B+D★ | 116M | DINOv3 ViT-B/16 | 2.5 | 5.14 | 6.28 | 0.149 | 10.30 | 37.0 | 0.088 |
| `l-d` | ColorMF-L+D | 406M | DINOv3 ViT-L/16 | 7.8 | 4.98 | 5.76 | 0.142 | 10.57 | 30.5 | 0.090 |

Parameters are the parameters used at inference. The frozen encoder is not counted, and neither
is the auxiliary head that is used only in training (the released files keep it). **ColorMF-B+D★** is ColorMF-B+D after Fréchet-distance post-training and
distilled autoguidance (`ag_weight = 2`). It is still one pass per sample, and its colors are the
most saturated of all the models. People preferred it to DDColor in 55% of 3867 blind pairwise
comparisons. **ColorMF-L+D** has the best FID and FD<sub>CLIP</sub>.

Which one to use:

- **`b-d-star`** for photographs. It is the default model and was used in the study with people.
- **`l-d`** if you want the most accurate colors and can wait 3× longer.
- **`b`** if you cannot accept the DINOv3 license, or want a model without pretrained parts.
- **`tiny`** and **`s`** for quick experiments and CPU use.
- **`best-overall-256`** or **`best-overall-512`** for real old photographs (see below).

### Best Overall models for old photographs

`best-overall-256` and `best-overall-512` are tuned for real black-and-white photographs from the
past, with scratches, dust, fading and other damage:

- **More data:** about 15M unique images after filtering, roughly 12× ImageNet-1k (ImageNet-21k
  without the ImageNet-1k validation images, Open Images, PASS, LAION, COYO and smaller photo
  collections).
- **Historical colour photographs** were added to training, cleaned of colour casts, fading and
  toned monochrome prints.
- **Aged inputs:** during training the gray input is aged synthetically (orthochromatic film
  response, faded tones, uneven exposure and vignetting, blur, paper texture, scratches and dust,
  grain, JPEG artifacts, borders and tilt), followed by fine-tuning on historical colour
  photographs with a weak adversarial loss and a penalty on an overall colour cast.

| name | base model | input | parameters | encoder | strong side |
|---|---|---|---:|---|---|
| `best-overall-256` | ColorMF-B+D | 256×256 | 116M | DINOv3 ViT-B/16 | fewest overall colour casts on old photographs |
| `best-overall-512` | ColorMF-L+D | 512×512 | 407M | DINOv3 ViT-L/16 | finer colour details |

`best-overall-512` was further fine-tuned at 512×512 on 2.6M photographs with a short side of at
least 512 pixels and 10.5k historical colour photographs. Training code for these two models is
not part of this repository.

## Training

Training reads a manifest: a text file with one image path per line, relative to the manifest
file or absolute. List the ImageNet-1k training images in `data/imagenet/train_256.txt` (images of
any size: the data loader resizes and center-crops them to 256×256; storing them pre-resized with
the short side 256 makes loading faster) and run:

```bash
python train.py --config configs/colormf_b_d.yaml
```

The configs in `configs/` are the ones that trained the released models: Muon with learning rate
1e-3, global batch 256, bf16, 500 epochs with a linear learning-rate decay over the last 50, and
EDM2 power-function EMA (`ema_500` is the evaluated variant). ColorMF-B takes 6.5 days on four
H200 GPUs. Set `training.devices` and `data.batch_size` (per GPU) for your machine, keeping their
product at 256. The guidance branch (masked luminance, `training.cfg`) is trained into the same
network, so sampling stays one pass.

ColorMF-B+D★ is made from ColorMF-B+D in two post-training stages:

```bash
python scripts/compute_fd_stats.py --config configs/posttrain_fd_b_d.yaml   # real / generated statistics
python posttrain_fd.py --config configs/posttrain_fd_b_d.yaml               # Fréchet-distance post-training, use step 25000
python posttrain_agdistill.py --config configs/posttrain_agdistill_b_d_star.yaml  # distilled autoguidance
```

`scripts/export_release.py` turns a Lightning checkpoint into the released format
(`config.json` + `model.safetensors`).

## Evaluation

```bash
# Once: decode and center-crop ImageNet val images 1-5000, compute FID reference statistics.
python -m eval.imagenet_val5k prepare --source /path/to/imagenet/val
# Any released model (a local directory, e.g. from `hf download AdelZakirov/ColorMF --local-dir weights`),
# with the paper's settings stored in its config.json:
python -m eval.imagenet_val5k run --checkpoint weights/b-d-star --output runs/b-d-star --sample-seeds 1 2
```

The run reports FID, LPIPS, ΔE00, PSNR, colorfulness and diversity. For a Lightning checkpoint,
pass `--omega 2` and `--ema-variant 500` as well.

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

## Acknowledgements

ColorMF builds on [Pixel MeanFlow](https://github.com/Lyy-iiis/pMF) and
[MeanFlow](https://arxiv.org/abs/2505.13447), uses [DINOv3](https://github.com/facebookresearch/dinov3)
features, the [FD loss](third_party/fd_loss/UPSTREAM.md) for post-training and
[Muon](https://github.com/KellerJordan/Muon) for optimization. The example photographs are from the
Journalistic Picture Archive (JOKA) of the Finnish Heritage Agency, via
[Finna](https://www.finna.fi), under CC BY 4.0; see [examples/images/README.md](examples/images/README.md).

## License

The code is released under the [MIT License](LICENSE). The model weights are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): they were trained on ImageNet,
whose terms allow non-commercial research use only. The `-d` models also depend on DINOv3, which
has its own license.
