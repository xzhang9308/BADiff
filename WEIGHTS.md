# Public weights

BADiff learns every controller and output head from scratch for each model, dataset and step count. Prepare only the frozen backbone for your chosen run. The same verified backbone directory can serve several step counts. Use a separate run directory for each.

The commands below assume an installed package and a working directory with space for the downloads and the prepared copy. Obtain each model under its own terms. Downloads are separate from `python -m badiff.assets`, which reads local files, checks the [SHA-256 pins](src/badiff/assets.py) and writes a **new** directory named `<dataset>-<model>`. Keep that directory unchanged. Training and evaluation repeat the checks.

## DDIM and CelebA-HQ LDM

The DDIM sampler uses Google pixel diffusion weights for [CelebA-HQ](https://huggingface.co/google/ddpm-celebahq-256), [Church](https://huggingface.co/google/ddpm-church-256) or [Bedroom](https://huggingface.co/google/ddpm-bedroom-256). The [CompVis CelebA-HQ LDM](https://huggingface.co/CompVis/ldm-celebahq-256) includes the U-Net and VQ decoder.

Set the first line to your desired pair and run the block in a shell.

```sh
group=celeba-ddim
python - "$group" <<'PY'
import sys
from huggingface_hub import snapshot_download

group = sys.argv[1]
repo, revision = {
    "celeba-ddim": ("google/ddpm-celebahq-256", "cd5c944777ea2668051904ead6cc120739b86c4d"),
    "church-ddim": ("google/ddpm-church-256", "5a1118b5a35e744d59a4215a8c72a4d7619b9e04"),
    "bedroom-ddim": ("google/ddpm-bedroom-256", "d6ccd889ac8a4c072ae35e63fed664718cdaa060"),
    "celeba-ldm": ("CompVis/ldm-celebahq-256", "03978f22272a3c2502da709c3940e227c9714bdd"),
}[group]
snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.bin"],
                  local_dir="downloads/" + group)
PY
python -m badiff.assets --dataset "${group%-*}" --model "${group#*-}" \
    --source "downloads/$group" --output "assets/$group"
```

## Other CompVis LDMs

Choose a [CompVis archive](https://github.com/CompVis/latent-diffusion#pretrained-ldms). Church uses KL-8. Bedroom and FFHQ use VQ-4. Keep the original ZIP intact. The preparation command checks the archive, extracts only `model.ckpt` and checks it again.

```sh
dataset=church
case "$dataset" in
    church) archive=lsun_churches.zip ;;
    bedroom) archive=lsun_bedrooms.zip ;;
    ffhq) archive=ffhq.zip ;;
esac
mkdir -p downloads
curl -fL --retry 3 "https://ommer-lab.com/files/latent-diffusion/$archive" -o "downloads/$archive"
python -m badiff.assets --dataset "$dataset" --model ldm \
    --source "downloads/$archive" --output "assets/$dataset-ldm"
```

## LFM DiT

Select the matching **DiT** file from the [LFM authors' release](https://github.com/VinAIResearch/LFM). These unconditional models predict a velocity field and use Euler integration. The two files named `model_475.pth` have different weights. Save the downloaded file as `downloads/<dataset>.pth`.

| Dataset key | Published checkpoint | Save as |
| --- | --- | --- |
| `celeba` | [model_475.pth](https://drive.google.com/file/d/1yMPbF_4stAGkxx7bWDO1HrRdolgoCfuM/view) | `downloads/celeba.pth` |
| `church` | [model_575.pth](https://drive.google.com/file/d/1gl2dEewBrVGI0QD4y8A5U5R5575iDHZB/view) | `downloads/church.pth` |
| `bedroom` | [model_550.pth](https://drive.google.com/file/d/1KL8gS8Nf1hqnz1KgHhJI76jRdoT__Bh9/view) | `downloads/bedroom.pth` |
| `ffhq` | [model_475.pth](https://drive.google.com/file/d/1VyOlieezsaVAT_FSq3T032RHFA9y6FqI/view) | `downloads/ffhq.pth` |

All four models use the same frozen [Stability AI VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse).

```sh
dataset=celeba
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("stabilityai/sd-vae-ft-mse",
                  revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
                  allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
                  local_dir="downloads/vae")
PY
python -m badiff.assets --dataset "$dataset" --model dit \
    --source "downloads/$dataset.pth" --vae downloads/vae --output "assets/$dataset-dit"
```

## Fixed feature and loss networks

The [pytorch-fid Inception](https://github.com/mseitzer/pytorch-fid) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity) SqueezeNet weights are common to all runs. To populate the PyTorch cache in advance, execute the following once with network access in the training environment. Keep the same `TORCH_HOME` when running offline. LPIPS includes its learned calibration weights in the installed package.

```sh
python - <<'PY'
from hashlib import sha256
from pathlib import Path

import lpips
import torch
from badiff.metrics import encoder

encoder("cpu")
lpips.LPIPS(net="squeeze")

cache = Path(torch.hub.get_dir()) / "checkpoints"
expected = {
    "pt_inception-2015-12-05-6726825d.pth": "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
    "squeezenet1_1-b8a52dc0.pth": "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",
}
for name, digest in expected.items():
    path = cache / name
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch for {path}")
    print(f"Verified {path}")
PY
```
