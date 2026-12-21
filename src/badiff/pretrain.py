# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Train a new trajectory controller, FiLM and readout on one fixed grid."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import ddim, ldm
from .bootstrap import bootstrap
from .common import digest, stage_seed
from .initialize import initialize
from .metrics import encoder, real_features
from .protocol import teacher_seeds
from .router import TrajectoryModel
from .train import write_json
from .trajectory import train_router

ORDER = ("warmup.pt", "model.pt", "initial.pt")


class _Stages:
    """Only publish fully written stages bound to the current group."""

    def __init__(self, root, identity, resume):
        self.root = root
        self.record = root / "pretrain.json"
        if resume and self.record.exists():
            self.info = json.loads(self.record.read_text())
            if self.info["identity"] != identity:
                raise ValueError("Unrelated pretraining run")
            completed = self.info["completed"]
            if tuple(completed) != ORDER[: len(completed)]:
                raise ValueError("Invalid pretraining order")
            for name, expected in completed.items():
                if digest(root / name) != expected:
                    raise ValueError(f"Changed pretraining artifact: {name}")
        else:
            root.mkdir(parents=True, exist_ok=False)
            self.info = dict(identity=identity, completed={})
            write_json(self.record, self.info)

    def run(self, name, fit):
        path = self.root / name
        done = self.info["completed"]
        if name not in done:
            if ORDER[len(done)] != name:
                raise ValueError("Unexpected stage")
            print("Pretraining", name, flush=True)
            with TemporaryDirectory(dir=self.root) as tmp:
                result = fit(Path(tmp))
                result.replace(path)
            done[name] = digest(path)
            write_json(self.record, self.info)
        return path


def check_pair(identity, router, initial):
    if initial != router.parent / "initial.pt" or router.name != "model.pt":
        raise ValueError("Expected a single pretraining directory")
    record = router.parent / "pretrain.json"
    if not record.is_file():
        raise ValueError("Missing pretraining identity")
    receipt = json.loads(record.read_text())
    hashes = receipt["completed"]
    if (
        receipt["identity"] != identity
        or tuple(hashes) != ORDER
        or any(hashes[p.name] != digest(p) for p in (router, initial))
    ):
        raise ValueError("Router and initialization must belong to the same pretraining run")


def _fit_controller(args, device, stages):
    def seed(name):
        return stage_seed(args.dataset, args.model, args.steps, name)

    if args.model == "ddim":
        native = ddim.PixelBackbone(args.backbone, args.steps, device)
        factory = TrajectoryModel
    else:
        native = ldm.native_for(args.backbone, args.steps, device)
        factory = ldm.policy_for(args.backbone)
    torch.manual_seed(seed("controller"))
    controller = factory(args.steps).to(device)

    def warmup(folder):
        teachers = bootstrap(
            native,
            controller,
            encoder(device),
            device,
            seeds=teacher_seeds(args.dataset, args.model, args.steps),
            seed=seed("bootstrap"),
            cache=stages.root / "teachers",
        )
        path = folder / "warmup.pt"
        torch.save(dict(weights=controller.state_dict(), teachers=teachers), path)
        return path

    path = stages.run("warmup.pt", warmup)
    state = torch.load(path, map_location="cpu", weights_only=True)
    controller.load_state_dict(state["weights"])
    controller.eval().requires_grad_(False)
    return stages.run(
        "model.pt",
        lambda folder: train_router(
            args.model,
            native,
            controller,
            args.files,
            folder,
            device,
            state["teachers"],
            seed=seed("router"),
        ),
    )


def pretrain(args, device):
    stages = _Stages(args.router.parent, args.identity, args.resume)
    if "model.pt" not in stages.info["completed"]:
        _fit_controller(args, device, stages)

    def fit_initial(folder):
        torch.manual_seed(stage_seed(args.dataset, args.model, args.steps, "initialize"))
        real = real_features(args.data / "train", 2048, encoder(device), device)
        return initialize(
            args.model, args.backbone, args.router, real, folder, device, args.steps, args.dataset
        )

    stages.run("initial.pt", fit_initial)
    check_pair(args.identity, args.router, args.initial)
    print("Completed independent pretraining", args.run.name, flush=True)
