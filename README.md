<h1 align="center">BADiff: Bandwidth Adaptive Diffusion Model</h1>

<p align="center">
  Xi&nbsp;Zhang · Hanwei&nbsp;Zhu · Yan&nbsp;Zhong · Jiamang&nbsp;Wang · Weisi&nbsp;Lin<br>
  <strong>NeurIPS 2025</strong> · Official reimplementation
</p>

<p align="center">
  <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/34aec5ab2f99a8f592e0cca4974013f2-Abstract-Conference.html"><strong>Paper</strong></a> ·
  <a href="#updates">Updates</a> ·
  <a href="#joint-training-across-sampling-steps-and-bitrates">Joint training</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#to-do-list">To-do list</a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="#license">License</a> ·
  <a href="#citation">BibTeX</a>
</p>

**BADiff adapts image generation to the available bandwidth.** Given a file size limit, a learned controller decides which denoising steps to skip and when to stop for each image.

[![Figure 1. Conventional diffusion compresses an image after generation. BADiff also uses the available bandwidth during generation.](docs/figures/figure1.png)](https://proceedings.neurips.cc/paper_files/paper/2025/file/34aec5ab2f99a8f592e0cca4974013f2-Paper-Conference.pdf#page=2)

*Figure 1 from the paper. The conventional pipeline compresses a finished image (top). BADiff uses the bandwidth budget during generation (bottom).*

This reimplementation uses public pretrained backbones and a new training protocol for 256 × 256 RGB images. At sampling and evaluation time, it adjusts the quality of lossy JPEG XL compression to meet the file size limit.

## Updates

- **2026-12-29** — Added [joint training across sampling steps and bitrates](#joint-training-across-sampling-steps-and-bitrates) for DDIM, LDM and DiT.
- **2026-12-22** — Released the [official reimplementation](https://github.com/xzhang9308/BADiff/tree/50bcd7d5a3199a9a5f097ce3564de525d8dba1f4) with separate training for each step count.
- **2025-10-24** — Published the [method overview and architecture diagram](https://github.com/xzhang9308/BADiff/tree/33102258e71eb9c7f4a1c478f55ebdb8cdbf1bf9).

## Joint training across sampling steps and bitrates

**Train once per backbone and dataset.** Reuse that checkpoint across sampling schedules (`--steps`) and bitrate limits (`--bpp`) at inference time.

| Model | Datasets | Full sampler |
| --- | --- | --- |
| [DDIM](WEIGHTS.md#ddim-and-celeba-hq-ldm) | CelebA-HQ, Church, Bedroom | Pixel DDIM, trailing |
| [LDM](WEIGHTS.md) | CelebA-HQ, Church, Bedroom, FFHQ | Latent DDIM, leading |
| [DiT](WEIGHTS.md#lfm-dit) | CelebA-HQ, Church, Bedroom, FFHQ | LFM DiT, Euler |

- **Training** uses 100, 150, 200, 250, 300, 350 and 400 steps, with bitrates sampled continuously from 0.25 to 2.0 bits per pixel (bpp).
- **Inference** accepts any bitrate in that range and all seven training schedules, plus four held-out schedules of 125, 275, 375 and 500 steps.

## Quick start

This example trains BADiff for DDIM on CelebA-HQ, then uses the same checkpoint at two different step counts and bitrates.

### Install

Use Linux, Python 3.10 or 3.11 and a CUDA GPU with bfloat16 support. Install the [libjxl](https://github.com/libjxl/libjxl) 0.12.0 tools and a CUDA build of PyTorch matching the [requirements](requirements.txt). Run the commands from the repository root.

```sh
python -m pip install '.[data]'
command -v cjxl && command -v djxl && command -v butteraugli_main
badiff list
```

### Prepare the inputs

1. Prepare [CelebA-HQ](DATA.md#celeba-hq) in `data/celeba/` with 2,048 training images and 4,096 separate FID reference images.
2. Prepare the [pretrained DDIM backbone](WEIGHTS.md#ddim-and-celeba-hq-ldm) with `group=celeba-ddim` in `assets/celeba-ddim/`.
3. For offline use, cache the [Inception and LPIPS weights](WEIGHTS.md#fixed-feature-and-loss-networks) in advance.

Optionally, check the backbone, JPEG XL tools and gradients before training.

```sh
badiff smoke --model ddim --dataset celeba --steps 100
```

### Train on CelebA-HQ

```sh
CUDA_VISIBLE_DEVICES=0 badiff start --model ddim --dataset celeba
```

This command keeps the pretrained backbone frozen and learns all BADiff parameters from scratch across the seven training schedules. For [sampling](docs/guide.md#sampling), keep the backbone in `assets/celeba-ddim/` and the three files `shared.pt`, `shared.json` and `recipe.json` in `runs/celeba-ddim/`.

Use `--resume` to [continue an interrupted run](docs/guide.md#resume-an-interrupted-run). See the [training guide](docs/guide.md#training) for multi-GPU training and examples with LDM and DiT.

### Generate an image

These examples reuse the same seed with a 100-step schedule seen during training and a held-out 500-step schedule. The `--steps` argument sets the length of the full schedule. BADiff can use fewer denoising calls.

```sh
badiff sample --model ddim --dataset celeba --steps 100 \
    --seed 19300000 --bpp 0.75 --output samples/face-100.jxl

badiff sample --model ddim --dataset celeba --steps 500 \
    --seed 19300000 --bpp 1.13 --output samples/face-500.jxl

djxl samples/face-500.jxl samples/face-500.png
```

At 1.13 bpp, the JPEG XL file must fit within **9,256 bytes**. The sampler writes a new file only if it fits and reports its size (`bytes`), actual denoising calls (`calls`) and stopping position (`pos`).

## Evaluation

Compare BADiff with full sampling. Both methods use the same seeds and JPEG XL byte limits at 0.75, 1.00, 1.25, 1.50 and 1.875 bpp. First check the pipeline with 32 requests per rate. The loop reuses those results and evaluates 2,048 requests per rate for each schedule.

```sh
badiff quality --model ddim --dataset celeba --steps 100 --count 32

for steps in 100 200 500; do
    badiff quality --model ddim --dataset celeba --steps "$steps"
done
```

For 100 steps, see `runs/celeba-ddim/steps-100/quality/`. Use `fid-32.json` for the initial check and `fid-2048.json` for the full comparison. Each entry in `rates` covers one bitrate. FID uses the same 4,096 reference images for both methods.

| Field | Meaning |
| --- | --- |
| `paired.n` | Seeds for which both methods delivered an image within budget |
| `paired.fid` / `paired.full_fid` | FID of decoded images on those paired seeds for BADiff / full sampling |
| `paired.delta` | BADiff FID minus full-sampling FID. Negative values favor BADiff. |
| `arms.badiff.calls` / `arms.full.calls` | Mean denoising calls across all requests, including failed deliveries |
| `calls_percent` | Percentage change in mean calls relative to full sampling. Negative values indicate fewer calls. |

For [timing](docs/guide.md#fid-and-timing), run `badiff evaluate --model ddim --dataset celeba --steps 100` separately on an exclusive GPU. It writes `runs/celeba-ddim/steps-100/eval.json`.

## To-do list

- [ ] Add WebP and AVIF alongside JPEG XL.
- [ ] Add support for Stable Diffusion 1.5 (SD 1.5) and Stable Diffusion XL (SDXL).
- [ ] Support training and evaluation at 512 × 512 and 1024 × 1024.

## License

The BADiff source code and documentation are released under the **[NTUitive Dual License Agreement](LICENSE) (Non-Commercial Use Only)**. You may use, copy, modify and distribute the software for non-commercial purposes, including academic research and teaching, subject to the terms of the agreement.

Commercial use requires a separate license. For licensing inquiries, please contact [NTUitive](https://www.ntuitive.sg/contact-us).

Datasets and pretrained models remain subject to their own licenses.

## Citation

If you use BADiff in your research, please cite the paper and the [backbones](WEIGHTS.md) you use.

```bibtex
@inproceedings{zhang2025badiff,
  title     = {{BADiff}: Bandwidth Adaptive Diffusion Model},
  author    = {Zhang, Xi and Zhu, Hanwei and Zhong, Yan and Wang, Jiamang and Lin, Weisi},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  pages     = {36962--36987},
  year      = {2025},
  publisher = {Curran Associates, Inc.},
  doi       = {10.52202/085713-1242}
}
```
