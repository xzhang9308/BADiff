# Training and evaluation guide

[Quick start](../README.md#quick-start) · [Datasets](../DATA.md) · [Pretrained backbones](../WEIGHTS.md)

## Setup

Use Linux, Python 3.10 or 3.11, a CUDA GPU with bfloat16 support, the [pinned Python packages](../requirements.txt) and libjxl 0.12.0. Prepare the dataset and frozen weights for the selected pair. Cache the [feature and loss networks](../WEIGHTS.md#fixed-feature-and-loss-networks) before running offline.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
badiff list
CUDA_VISIBLE_DEVICES=0 badiff smoke --model ddim --dataset celeba --steps 100
```

The optional smoke test checks full sampling, JPEG XL delivery, replay and gradients with temporary parameters. It needs the selected backbone and codec tools but no training data or trained BADiff checkpoint.

## Training

Choose one of the following examples after preparing its inputs. Each command trains one checkpoint for the selected **model and dataset**, with all seven sampling schedules in the same run.

```sh
badiff start --model ddim --dataset celeba
badiff start --model ldm --dataset church
badiff start --model dit --dataset ffhq
```

Use `--backbone`, `--data` and `--run` to override `assets/<dataset>-<model>`, `data/<dataset>` and `runs/<dataset>-<model>`. Keep the backbone directory name. Start a fresh run when changing the dataset or model. Checkpoints trained separately for one step count cannot initialize this protocol.

### Multi-GPU training

Use one, two or four GPUs on a single machine. The following command trains the same DDIM recipe on four GPUs. Run it instead of the single-GPU command for that directory.

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
    --module badiff start --model ddim --dataset celeba
```

Each process loads a frozen backbone and shares it across schedules. Workers split trajectory collection by seed, distribute the rate intervals during optimization and synchronize gradients. Set `BADIFF_CODEC_WORKERS` to an integer from 1 to 8 to adjust the CPU workers per GPU for parallel JPEG XL operations. The default is 6.

### What the checkpoint learns

The [sampling grids](../src/badiff/grids.py) use 100, 150, 200, 250, 300, 350 and 400 steps. Pixel DDIM and latent DDIM use the actual next diffusion time, including when 1,000 is not divisible by the step count. LFM DiT uses a linear flow path with Euler integration. The controller receives the sampling horizon, local noise level and spacing between steps. The controller, output layers, modulation parameters and stopping rule are shared across schedules.

[Rate sampling](../src/badiff/shared.py) divides 0.25–2.0 bpp into seven equal intervals. Each seed determines one continuous draw per interval, rounded down to whole bytes. Teacher collection rotates through two intervals per seed. Controller and joint updates use all seven. The five evaluation rates are fixed for comparison.

| Stage | Training data and updates | Output |
| --- | --- | --- |
| [Teachers](../src/badiff/teachers.py) and [warm-up](../src/badiff/warmup.py) | 448 teacher trajectories, 64 per schedule. Fit the rate predictors and distill the adapter. | `warm.pt` |
| [Controller](../src/badiff/routing.py) | Two rounds of 2,688 updates with 168 teacher seeds each. Both rounds use all 2,048 training images for feature statistics. Each round uses a different half for the denoising loss. | `route1.pt`, `route2.pt` |
| [Initialization](../src/badiff/joint.py) | 224 new seeds for fitting the output and modulation layers | `initial.pt` |
| [Stopping rule](../src/badiff/calibration.py) | 2,688 calibration seeds | `stop.pt` |
| [Joint optimization](../src/badiff/joint.py) | 1,792 new seeds and 1,792 updates | `joint.pt` |
| [Final calibration and export](../src/badiff/pipeline.py) | 896 new seeds, followed by a checkpoint check on all supported schedules | `final_stop.pt`, `shared.pt` |

### Resume an interrupted run

Append `--resume` to the original `start` command. Keep the same number of training workers, code, inputs and codec binaries. BADiff checks the [recipe](../src/badiff/protocol.py) and record hashes before reuse. Completed stages are skipped. Collection fills missing records. An interrupted optimization restarts from its last completed stage or initialization checkpoint. Optimizer state is not saved at every update.

## Sampling

For the DDIM example, keep the prepared backbone in `assets/celeba-ddim/` and the following three files in the run directory. Sampling verifies the hashes of the BADiff source files, backbone files and codec executables against the training recipe.

```text
runs/celeba-ddim/
├── recipe.json
├── shared.json
└── shared.pt
```

The [sampling command](../README.md#generate-an-image) reads these files without training images or trajectory caches. The policy accepts all seven training schedules and four held-out schedules. Use 125, 275 or 375 steps for interpolation and 500 steps for extrapolation.

At 256 × 256 RGB, the byte limit is `floor(bpp × 8192)`. Sampling accepts any decimal rate from 0.25 to 2.0 bpp, inclusive. A file is written only if JPEG XL meets the limit. The reported `pos` is the stopping position on the full schedule. The `calls` field counts denoiser evaluations along the selected route.

## Evaluation

### Paired FID and denoising calls

```sh
badiff quality --model ddim --dataset celeba --steps 100 --count 32
badiff quality --model ddim --dataset celeba --steps 100
```

Quality evaluation can share a GPU with other jobs. It verifies cached records and resumes automatically. The second command continues to 2,048 requests per rate. Results at 32, 128, 256, 512 and 1,024 requests are preliminary. Use the same sample count and reference split when comparing FID.

For the example above, open `runs/celeba-ddim/steps-100/quality/fid-2048.json`. Each entry in `rates` uses the same seed for both methods, a common JPEG XL byte limit and 4,096 real reference images held out of training.

| Field | Interpretation |
| --- | --- |
| `target_bpp` | Maximum bitrate for the image |
| `raw` | FID before JPEG XL encoding |
| `paired` | FID on decoded images for seeds delivered by both methods |
| `paired.n`, `paired.delta` | Number of paired deliveries and BADiff FID minus full-sampling FID |
| `paired.paired_jackknife_95` | 95% interval for the FID difference with the real reference fixed, when at least eight pairs are available |
| `arms.badiff`, `arms.full` | Delivery count and rate, mean actual bpp on matched deliveries, and denoising calls |
| `delta_calls`, `calls_percent` | Difference and percentage change in mean calls relative to full sampling |

Denoising calls count actual U-Net or DiT forward passes. The mean includes every request, even if the codec did not meet the byte limit. Use `paired_calls` for the mean on matched deliveries only. The full sampler generates one endpoint per seed and encodes it separately at each rate. Each rate is charged the full generation cost.

### FID and timing

Use an exclusive GPU for `evaluate`. The evaluator checks other processes using `nvidia-smi` before and after measurement. It waits or repeats a request when the device is shared. The timing run uses a separate cache. To resume it, append `--resume` and keep the original worker count.

```sh
badiff evaluate --model ddim --dataset celeba --steps 100
```

Both evaluation commands can distribute seeds across multiple GPUs. For example, on four exclusive GPUs use

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
    --module badiff evaluate --model ddim --dataset celeba --steps 100
```

In `runs/celeba-ddim/steps-100/eval.json`, `generation_speedup` measures generation alone and `speedup` includes JPEG XL encoding and decoding. Values above 1 favor BADiff. Compare timings in the same software and hardware environment.

## Tests

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The [tests](../tests/) use synthetic inputs without downloading models. The codec integration test runs when `cjxl`, `djxl` and `butteraugli_main` are available.
