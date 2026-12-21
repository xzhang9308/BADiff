# Training and evaluation guide

[Quick start](../README.md#quick-start) · [Datasets](../DATA.md) · [Pretrained backbones](../WEIGHTS.md)

The original BADiff implementation used proprietary infrastructure. This release uses public backbones and a new training protocol. It includes source code only. Obtain the datasets and model weights under their respective terms.

## Setup

Use Linux, a CUDA GPU with bfloat16 support and a compatible driver. For new runs, use Python 3.10, the [pinned dependencies](../requirements.txt) and libjxl 0.12.0. Cache and verify the [feature and loss networks](../WEIGHTS.md#fixed-feature-and-loss-networks) before running offline.

The two reference environments shared the prepared splits, Diffusers 0.32.2 and pytorch-fid 0.3.0.

| Settings | PyTorch | TorchVision | NumPy | Pillow |
| --- | --- | --- | --- | --- |
| All 200-step runs, plus DDIM and CelebA-HQ LDM at 100 and 500 steps | 2.11.0+cu130 | 0.26.0 | 2.2.6 | 12.3.0 |
| At 100 and 500 steps, all DiT runs and LDM on Church, Bedroom and FFHQ | 2.12.1+cu130 | 0.27.1 | 1.26.4 | 12.2.0 |

Compare BADiff and full sampling in the same environment. Even with fixed seeds, GPU kernels, image decoders and codec builds can change the outputs and FID.

Run `badiff list` to see valid settings. Keep the following thread limits for training and evaluation. Choose one visible GPU per training process.

```sh
export CUDA_VISIBLE_DEVICES=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
badiff smoke --model ddim --dataset celeba --steps 100
```

This check uses fresh, temporary parameters to exercise the full trajectory, frozen parameters, replay and gradients across all five budgets. A new `badiff start` run performs the same check automatically.

## Training

Each setting has its own [stage seeds](../src/badiff/seeds.py). Only the public backbone and fixed feature and loss networks are shared across settings.

Train each setting in a separate directory with one process. For example, the following command reads `assets/ffhq-ldm/` and `data/ffhq/` and writes `runs/ffhq-ldm200/`.

```sh
badiff start --model ldm --dataset ffhq --steps 200
```

Use `--backbone`, `--data` and `--run` to change the parent directories while keeping the final directory names. Choose a new parent directory when repeating a setting.

| Stage | Work per setting | Output |
| --- | --- | --- |
| [Bootstrap](../src/badiff/bootstrap.py) | 128 full-sampling teacher examples and 1,920 distillation updates | `pretrain/warmup.pt` |
| [Controller](../src/badiff/trajectory.py) | Two rounds of 768 updates, each with 48 distinct teacher seeds. The rounds use disjoint seed sets and cover 2,048 real images in total. | `pretrain/model.pt` |
| [Initialization](../src/badiff/initialize.py) | 64 new seeds, each sampled at two budgets | `pretrain/initial.pt` |
| [Stopping](../src/badiff/stopping.py) | 768 calibration requests | `train/stop.json` |
| [Joint training](../src/badiff/train.py) | 512 new requests and 512 updates across five budgets | `train/joint.pt`, `train/config.json` |

### Resume an interrupted run

Repeat the original `start` or `evaluate` command with `--resume`. Keep the same code, executables, inputs and evaluation worker count. The [run identity](../src/badiff/protocol.py) also checks the stage seeds, data split and sampling grid.

BADiff reuses verified teacher shards, completed pretraining stages and cached trajectories. If joint training was interrupted, the optimizer restarts from that run’s initialization.

## Sampling

Use the prepared backbone and the following files from a completed run. Preserve their relative paths. Sampling requires neither training images nor trajectory caches.

```text
identity.json
pretrain/{pretrain.json,model.pt,initial.pt}
train/{training.json,stop.json,joint.pt,config.json}
```

The [image example](../README.md#generate-an-image) prints the byte limit, file size, number of model calls and stopping position. Choose a new output path for each sample.

## Evaluation

### FID

Use one GPU, which may be shared. The second command checks and reuses completed records from the first.

```sh
badiff quality --model ddim --dataset celeba --steps 100 --count 32
badiff quality --model ddim --dataset celeba --steps 100
```

The full report is `runs/celeba-ddim100/quality/fid-2048.json`. Summaries for 32, 128, 256, 512 and 1,024 requests are preliminary. Each entry in `rates` describes one budget.

| Field | Interpretation |
| --- | --- |
| `target_bpp` | Requested maximum rate |
| `raw` | FID before JPEG XL encoding |
| `paired` | FID on seeds delivered by both methods after decoding |
| `paired.n` | Number of matched deliveries |
| `paired.fid`, `paired.full_fid` | BADiff and full-sampling FID |
| `paired.delta` | BADiff FID minus full FID. Negative values favor BADiff. |
| `badiff`, `full` | Successful deliveries and mean actual bits per pixel |

Compare runs with the same sample count and reference split. Check delivery counts alongside FID. The paired jackknife interval holds the real reference fixed. Training also uses Inception features.

### FID and timing

Use an exclusive GPU. The evaluator waits if another process is using the device. Make sure `nvidia-smi` can see the current process ID.

```sh
badiff evaluate --model ddim --dataset celeba --steps 100
```

For a fresh evaluation on four exclusive GPUs, run

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
    --module badiff evaluate --model ddim --dataset celeba --steps 100
```

This command measures time independently of the quality-only run. In `runs/celeba-ddim100/eval.json`, `arms` holds each method’s statistics. The report includes FID before encoding and after decoding, `generation_speedup` for generation alone and `speedup` for the full pipeline including the codec. Values above 1 favor BADiff.

The baseline generates one image per seed. Its generation time counts toward each budget. Both methods use the same JPEG XL search to stay within the byte limit.

## Tests

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The [test suite](../tests/) uses synthetic inputs without downloading models. The codec integration test runs when `cjxl`, `djxl` and `butteraugli_main` are available.
