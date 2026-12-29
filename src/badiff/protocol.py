# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""One training identity per model and dataset, independent of the inference grid."""

import json
import shutil
from pathlib import Path

from . import __version__, shared
from .assets import PUBLIC, verify_backbone
from .common import ALLOWED, CAPS, GRIDS, STAGE, TEST, digest
from .data import verified_files
from .train import write_json

MODELS = ("ddim", "ldm", "dit")
DATASETS = ("celeba", "church", "bedroom", "ffhq")


def settings():
    for model in MODELS:
        for dataset in DATASETS:
            if (dataset, model) in PUBLIC:
                yield dataset, model


def codec_hashes():
    files = {}
    for tool in ("cjxl", "djxl", "butteraugli_main"):
        executable = shutil.which(tool)
        if not executable:
            raise FileNotFoundError(f"Missing {tool} on PATH. Install the libjxl tools.")
        files[tool] = digest(Path(executable))
    return files


def describe(args, data_hash, training_workers):
    from .grids import grid_times

    source = Path(__file__).resolve().parent
    return dict(
        protocol="BADiff",
        version=__version__,
        code={p.name: digest(p) for p in sorted(source.glob("*.py"))},
        codecs=codec_hashes(),
        dataset=args.dataset,
        model=args.model,
        backbone=verify_backbone(args.backbone, args.dataset, args.model),
        data=data_hash,
        grids={str(n): list(grid_times(args.model, n)) for n in GRIDS},
        byte_range=[ALLOWED.start, ALLOWED.stop - 1],
        training=dict(
            workers=training_workers,
            seed=STAGE,
            real=2048,
            seed_ranges={
                key: [seeds.start, seeds.stop]
                for key, seeds in (
                    ("teachers", shared.TEACHERS),
                    ("initialize", shared.INIT),
                    ("calibration", shared.CAL),
                    ("joint", shared.TAIL),
                    ("final_calibration", shared.RECAL),
                )
            },
        ),
        evaluation=dict(
            steps=list(TEST), caps=list(CAPS), reference=4096, paired=2048, start=19300000
        ),
    )


def bind_run(args, world=1, rank=0):
    """Check the input split and immutable training recipe before using cached tensors."""
    training = args.command == "start"
    fresh = training and not args.resume
    if args.run.is_symlink() or (args.dataset, args.model) not in settings():
        raise ValueError("Unexpected run path or unsupported model and dataset")
    manifest = args.run / "recipe.json"
    previous = None if fresh else json.loads(manifest.read_text())
    if args.command == "sample":
        data_hash = previous["data"]
    else:
        data_hash = digest(args.data / "splits.json")
        if rank == 0:
            verified_files(args.data, args.dataset, "train" if training else "reference")
    workers = world if training else previous["training"]["workers"]
    expected = describe(args, data_hash, workers)
    if fresh and rank == 0:
        args.run.mkdir(parents=True, exist_ok=False)
        write_json(manifest, expected)
    shared.barrier()
    if json.loads(manifest.read_text()) != expected:
        raise ValueError("Run does not match the model, data, source, codec or training workers")
    args.identity = digest(manifest)
    if not training:
        args.checkpoint = args.run / f"steps-{args.steps}"
        args.reference = args.data / "reference"
        args.identity += "-" + digest(args.run / "shared.pt")


def check_state(state, recipe, family, dataset):
    if (
        state.get("recipe") != recipe
        or state.get("family") != family
        or state.get("dataset") != dataset
        or state.get("train_grids") != list(GRIDS)
        or state.get("byte_range") != [ALLOWED.start, ALLOWED.stop - 1]
        or not {"policy", "model", "stop"} <= state.keys()
    ):
        raise ValueError("The shared checkpoint does not match this training recipe")
