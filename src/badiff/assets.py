# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Prepare and verify one frozen public backbone from local files. See WEIGHTS.md."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .common import digest


# SHA-256 of exactly the files that the loaders may read. In particular the
# CelebA-HQ VQ pipeline must have no assets.json marker for a custom decoder.
_DDIM = {
    "config.json": "32b2f0534ffcea4231d844a85087e1fd67d8f4d067e41c2149c38b079d8afaf5",
    "scheduler_config.json": "af2d0e17f61f358ffe9e671f285334b9a01c3bc8740834e3709b1efd5a4cdae5",
}
_VAE = {
    "config.json": "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e",
    "diffusion_pytorch_model.safetensors": "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
}
_ARCHIVES = {
    "bedroom": "a3bc15805b7f0b31d9938b51c71be01681ce6542b042e91f3adce7e9923f34e8",
    "church": "757743285e5d573b8367b779a1043efeb83655c9a9cf36e2fef847c83fb789fb",
    "ffhq": "26ed2cfd09313c56da26c74b90087c39ece53ff53cca77b3ed8a8d87b59fb1f7",
}
PUBLIC = {
    ("celeba", "ddim"): {
        **_DDIM,
        "diffusion_pytorch_model.bin": "efff89712093ad060ce99d9b461bbe542b49d8dd4ce30f23fe5761dca292361d",
    },
    ("church", "ddim"): {
        **_DDIM,
        "diffusion_pytorch_model.bin": "3111c176c9848d8d9b91d6fb8e2aa2945c220845aced8f47efb44f9deadd412c",
    },
    ("bedroom", "ddim"): {
        **_DDIM,
        "diffusion_pytorch_model.bin": "d0c4c246baad16eb12629b6a4d458fecf210483b76796e6fa9cd1756b217966a",
    },
    ("celeba", "ldm"): {
        "model_index.json": "d12cf6be9a699ad6aa103f6e795bb97ce48a1547b205d825f92e6f681909de0a",
        "scheduler/scheduler_config.json": "fcb92cd51b1e50621d8f928b05ed5d8a5b00bfda4d091ab2e2fcce3819e815eb",
        "unet/config.json": "91602eff6b1c093385e709431fc149aa58ad7e79428848b2b58c65332827bee0",
        "unet/diffusion_pytorch_model.bin": "33cb6f7c80ab207d68046b1594332ab34d64db44c10829e351c0ab17a28187ae",
        "vqvae/config.json": "3d94667c49b376b02888f7c17807e30ac5e9fb92bb0bcd274628dff36a4b599a",
        "vqvae/diffusion_pytorch_model.bin": "051f55600f2ae1a018b1c1e4c7e3c7ac81aaff9bb1cb35bb646aed1e30e16ad3",
    },
}
_CUSTOM = {
    ("bedroom", "ldm"): {
        "model.ckpt": "f2893f8000f40b0123304561ba297a90937419d432c389f5d52d4e49a72a1626",
    },
    ("church", "ldm"): {
        "model.ckpt": "cd54bb024b5e83d5bab8625e52ceb8dd98e77a329094a30aa045881287eaac55",
    },
    ("ffhq", "ldm"): {
        "model.ckpt": "912b96e5e3f47854ac901b0ac85247ae530d407be319c25880495e2fb113abc1",
    },
    ("celeba", "dit"): {
        **_VAE,
        "model.pth": "3d0ef3cf90b775bf175efd38bb76ad9b943821743e708cfb23b537304e8339af",
    },
    ("bedroom", "dit"): {
        **_VAE,
        "model.pth": "e262e38f3ecb178db0db2269286602fb86402015bfef6c9dfd780b044105d808",
    },
    ("church", "dit"): {
        **_VAE,
        "model.pth": "8e847690cc301c3930ef73213069dc6e5499a711d09c36aa9944ee203f3847e9",
    },
    ("ffhq", "dit"): {
        **_VAE,
        "model.pth": "c983aaf3353f41046d28b8f450b0551774a27fdba96796a2ae0933a3b04cddcc",
    },
}
EXTENDED = set(_CUSTOM)
PUBLIC.update(sorted(_CUSTOM.items()))


def _group(root, dataset, model):
    group = f"{dataset}-{model}"
    if (dataset, model) not in PUBLIC:
        raise ValueError(f"Unsupported backbone: {group}")
    if root.name != group:
        raise ValueError(f"Use a backbone directory named {group}")
    return group


def _record(dataset, model):
    record = dict(group=f"{dataset}-{model}", files=PUBLIC[dataset, model])
    if model == "ldm":
        record["archive"] = _ARCHIVES[dataset]
    return record


def verify_backbone(root, dataset, model):
    """Check every allowed file before loading any tensor or model configuration."""
    _group(root, dataset, model)
    files = PUBLIC[dataset, model]
    allowed = set(files)
    if (dataset, model) in EXTENDED:
        allowed.add("assets.json")
    actual = {
        p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir() or p.is_symlink()
    }
    if actual != allowed:
        raise ValueError(f"Unexpected or missing files in {root}: {sorted(actual ^ allowed)}")
    for name, expected in files.items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Check the source and revision.")
    if (dataset, model) not in EXTENDED:
        return dict(files)
    record = _record(dataset, model)
    if json.loads((root / "assets.json").read_text()) != record:
        raise ValueError(f"Invalid backbone manifest in {root}")
    return record


def prepare(dataset, model, source, output, *, vae=None):
    """Create an isolated loader directory, publishing only after verification."""
    group = _group(output, dataset, model)
    if (vae is not None) != (model == "dit"):
        raise ValueError("--vae is required for DiT only")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a fresh output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / group
        root.mkdir()
        if model == "ldm" and dataset in _ARCHIVES:
            if digest(source) != _ARCHIVES[dataset]:
                raise ValueError(f"Wrong CompVis archive for {dataset}: {source}")
            with ZipFile(source) as archive, archive.open("model.ckpt") as stream:
                with (root / "model.ckpt").open("xb") as out:
                    shutil.copyfileobj(stream, out, 1 << 20)
        else:
            inputs = {name: source / name for name in PUBLIC[dataset, model]}
            if model == "dit":
                inputs = {name: vae / name for name in _VAE}
                inputs["model.pth"] = source
            for name, path in inputs.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, root / name)
        if (dataset, model) in EXTENDED:
            (root / "assets.json").write_text(json.dumps(_record(dataset, model), sort_keys=True))
        result = verify_backbone(root, dataset, model)
        root.rename(output)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted({ds for ds, _ in PUBLIC}), required=True)
    parser.add_argument("--model", choices=sorted({m for _, m in PUBLIC}), required=True)
    parser.add_argument(
        "--source", type=Path, required=True, help="Snapshot, CompVis ZIP or LFM file"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New <dataset>-<model> directory"
    )
    parser.add_argument("--vae", type=Path, help="Local VAE snapshot for DiT")
    args = parser.parse_args()
    try:
        prepare(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {args.output}")


if __name__ == "__main__":
    main()
