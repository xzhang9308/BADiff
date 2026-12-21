<h1 align="center">BADiff: Bandwidth Adaptive Diffusion Model</h1>

<p align="center">
  Xi&nbsp;Zhang · Hanwei&nbsp;Zhu · Yan&nbsp;Zhong · Jiamang&nbsp;Wang · Weisi&nbsp;Lin<br>
  <strong>NeurIPS 2025</strong> · Official reimplementation
</p>

<p align="center">
  <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/34aec5ab2f99a8f592e0cca4974013f2-Abstract-Conference.html"><strong>Paper</strong></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#to-do-list">To-do list</a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="#license">License</a> ·
  <a href="#citation">BibTeX</a>
</p>

**BADiff adapts image generation to the available bandwidth.** A learned controller uses the transmission budget to decide how many denoising steps to skip and when to stop for each image.

[![Figure 1. Conventional diffusion compresses an image after generation. BADiff also uses the available bandwidth during generation.](docs/figures/figure1.png)](https://proceedings.neurips.cc/paper_files/paper/2025/file/34aec5ab2f99a8f592e0cca4974013f2-Paper-Conference.pdf#page=2)

*Figure 1. The conventional pipeline compresses a finished image (top). BADiff also uses the bandwidth budget during generation (bottom).*

**About this release.** We rebuilt BADiff with public diffusion backbones and a new training protocol because the original code relied on proprietary infrastructure. Figure 1 shows the original lossless pipeline. In this release, both BADiff and the full-sampling baseline search for JPEG XL settings that keep each file within the same byte limit.

## Supported experiments

| Model | Datasets | Full sampler | Steps |
| --- | --- | --- | --- |
| [DDIM](WEIGHTS.md#ddim-and-celeba-hq-ldm) | CelebA-HQ, Church, Bedroom | Pixel DDIM, trailing | 100, 200, 500 |
| [LDM](WEIGHTS.md) | CelebA-HQ, Church, Bedroom, FFHQ | Latent DDIM, leading | 100, 200, 500 |
| [DIT](WEIGHTS.md#lfm-dit) | CelebA-HQ, Church, Bedroom, FFHQ | LFM DiT, Euler | 100, 200, 500 |

**Each backbone, dataset and step count has its own BADiff parameters.** For example, the 100-step and 200-step DDIM runs on CelebA-HQ share the frozen diffusion backbone. Each run trains its controller and output layers from scratch, calibrates its own stopping rule and covers all five rate budgets.

## Quick start

This example trains BADiff with a 100-step DDIM sampler on CelebA-HQ. You can start from the [public backbone weights](WEIGHTS.md) without a pretrained BADiff checkpoint.

### Install

Use Linux, Python 3.10 or 3.11 and an NVIDIA GPU with bfloat16 support. Install [libjxl](https://github.com/libjxl/libjxl) with its command-line tools. Check the [Python requirements](requirements.txt) and use a CUDA build of PyTorch compatible with your driver. Run these commands from the repository root.

```sh
python -m pip install '.[data]'
command -v cjxl djxl \
    butteraugli_main
badiff list
```

### Prepare the inputs

1. Prepare [CelebA-HQ](DATA.md#celeba-hq) in `data/celeba/`. The training and FID reference sets use disjoint images.
2. Follow the [DDIM instructions](WEIGHTS.md#ddim-and-celeba-hq-ldm) with `group=celeba-ddim` to create `assets/celeba-ddim/`.
3. For offline runs, cache the [Inception and LPIPS weights](WEIGHTS.md#fixed-feature-and-loss-networks) in advance.

### Train on CelebA-HQ

```sh
export CUDA_VISIBLE_DEVICES=0
badiff start --model ddim \
    --dataset celeba --steps 100
```

This command checks the backbone and codec, trains the controller, initializes the output layers, calibrates early stopping and runs joint training. Inspect the [stage outputs](docs/guide.md#training) in `runs/celeba-ddim100/`.

To [resume an interrupted run](docs/guide.md#resume-an-interrupted-run), repeat the command with `--resume`. Use `badiff list` to find other supported combinations of `--model`, `--dataset` and `--steps`.

### Generate an image

After training, generate an image at a budget of 1.25 bits per pixel and decode the file.

```sh
badiff sample --model ddim \
    --dataset celeba --steps 100 \
    --seed 19300000 --bpp 1.25 \
    --output samples/face.jxl

djxl samples/face.jxl \
    samples/face.png
```

For this 256 × 256 image, the file must fit within **10,240 bytes**. The sampler reports the actual file size, model calls and stopping position. Skipping steps and stopping early can reduce the number of calls below 100. Use a new output path for each image.

## Evaluation

### Image quality

A shared GPU is sufficient for FID. Start with 32 requests to check the pipeline. The second command verifies existing records and continues to 2,048 requests.

```sh
badiff quality --model ddim \
    --dataset celeba --steps 100 \
    --count 32

badiff quality --model ddim \
    --dataset celeba --steps 100
```

Open `runs/celeba-ddim100/quality/fid-2048.json`. For each budget, **a negative `paired.delta` favors BADiff**. Check `paired.n` alongside it. The comparison includes only seeds for which both methods delivered a file within the limit, so the paired count can be lower than 2,048.

| Field | Meaning |
| --- | --- |
| `paired.n` | Number of matched deliveries |
| `paired.fid` | BADiff FID after decoding |
| `paired.full_fid` | Full-sampling FID after decoding |
| `paired.delta` | BADiff FID minus full-sampling FID |

### Image quality and speed

Use an exclusive GPU for timing. The evaluator waits while another process uses the device. Make sure `nvidia-smi` can see the current process ID.

```sh
badiff evaluate --model ddim \
    --dataset celeba --steps 100
```

Open `runs/celeba-ddim100/eval.json` and compare the two speedups. **Values above 1 mean BADiff is faster.**

- `generation_speedup` measures generation alone.
- `speedup` includes JPEG XL encoding and decoding.

See the [evaluation guide](docs/guide.md#evaluation) for the timing protocol and multi-GPU commands.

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
@inproceedings{NEURIPS2025_34aec5ab,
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
