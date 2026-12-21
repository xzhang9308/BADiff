# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Bind a BADiff run to one recipe, its inputs and the installed source."""

import json
import shutil
from pathlib import Path

from . import __version__
from .assets import PUBLIC, EXTENDED, verify_backbone
from .common import CAPS, STEPS, digest, stage_seed, timesteps
from .data import verified_files

MODELS = ("ddim", "ldm", "dit")
DATASETS = ("celeba", "church", "bedroom", "ffhq")

# Explicit, permanent block numbers keep RNG streams stable if the catalog changes.
# Each domain reserves 4,000 seeds and each grid reserves 1,000 within that block.
BLOCKS = {
    ("celeba", "ddim"): 0,
    ("church", "ddim"): 1,
    ("bedroom", "ddim"): 2,
    ("celeba", "ldm"): 3,
    ("bedroom", "dit"): 4,
    ("bedroom", "ldm"): 5,
    ("celeba", "dit"): 6,
    ("church", "dit"): 7,
    ("church", "ldm"): 8,
    ("ffhq", "dit"): 10,
    ("ffhq", "ldm"): 11,
}
GRIDS = {100: 1, 200: 2, 500: 3}


def settings():
    for model in MODELS:
        for steps in STEPS:
            for dataset in DATASETS:
                if (dataset, model) in PUBLIC:
                    yield dataset, model, steps


def teacher_seeds(dataset, model, steps):
    if (dataset, model, steps) not in settings():
        raise ValueError("Unsupported recipe. Run 'badiff list' for the supported settings.")
    start = 800000 + 4000 * BLOCKS[dataset, model] + 1000 * GRIDS[steps]
    return range(start, start + 128)


def codec_hashes():
    files = {}
    for tool in ("cjxl", "djxl", "butteraugli_main"):
        executable = shutil.which(tool)
        if not executable:
            raise FileNotFoundError(f"Missing {tool} on PATH. Install the libjxl tools.")
        files[tool] = digest(Path(executable))
    return files


def describe(args):
    source = Path(__file__).resolve().parent
    seeds = teacher_seeds(args.dataset, args.model, args.steps)
    if args.command == "sample":
        # The original split is bound to the trained weights. No images are needed here.
        data_hash = json.loads((args.run / "identity.json").read_text())["data"]
    else:
        data_hash = digest(args.data / "splits.json")
    return dict(
        protocol="BADiff",
        version=__version__,
        code={p.name: digest(p) for p in sorted(source.glob("*.py"))},
        codecs=codec_hashes(),
        dataset=args.dataset,
        model=args.model,
        steps=args.steps,
        grid=list(timesteps(args.steps, args.model != "ddim")),
        caps=list(CAPS),
        backbone=verify_backbone(args.backbone, args.dataset, args.model),
        data=data_hash,
        controller_seed=stage_seed(args.dataset, args.model, args.steps, "controller"),
        teacher_seeds=[seeds.start, seeds.stop],
        training=dict(
            real=2048,
            teachers=128,
            distill=1920,
            rounds=2,
            round_size=48,
            updates=768,
            initialize=64,
            calibrate=768,
            joint=512,
            distribution=1.08,
        ),
        evaluation=dict(reference=4096, paired=2048, start=19300000),
    )


def bind_run(args):
    expected = f"{args.dataset}-{args.model}{args.steps}"
    if args.run.name != expected or args.run.is_symlink() or args.data.name != args.dataset:
        raise ValueError("Inconsistent dataset or run path")
    inputs = describe(args)
    if args.command != "sample":
        split = "train" if args.command == "start" else "reference"
        args.files = verified_files(args.data, args.dataset, split)
    manifest = args.run / "identity.json"
    if args.command == "start" and not args.resume:
        args.run.mkdir(parents=True, exist_ok=False)
        with manifest.open("x") as f:
            json.dump(inputs, f, indent=2)
    elif json.loads(manifest.read_text()) != inputs:
        raise ValueError("Unrecognized run, grid, data, backbone, codec or code")
    args.identity = digest(manifest)
    args.checkpoint = args.run / "train"
    args.router = args.run / "pretrain" / "model.pt"
    args.initial = args.run / "pretrain" / "initial.pt"
    args.real = args.data / "train"
    args.reference = args.data / "reference"
    print("Verified", expected, "identity", args.identity, flush=True)
