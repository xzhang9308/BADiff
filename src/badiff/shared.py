# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Process-local training context, balanced budget draws and verified stage records."""

import json

import numpy as np
import torch
import torch.distributed as dist

from . import train
from .common import GRIDS, STAGE, digest

# Each CLI invocation owns one (model, dataset) pair. Only the frozen backbone
# and the learned parameters are shared among its sampling grids.
FAMILY = DATASET = None
ROOT = DATA = MODEL = None
LATENT = False
DEVICE = torch.device("cpu")
rank, world = 0, 1

TEACHERS = range(21000000, 21000448)
INIT = range(21100000, 21100224)
CAL = range(21200000, 21202688)
TAIL = range(21300000, 21301792)
RECAL = range(21400000, 21400896)


def configure(args, device, workers=1, worker=0):
    global FAMILY, DATASET, LATENT, ROOT, DATA, MODEL, DEVICE, rank, world
    if workers not in (1, 2, 4) or not 0 <= worker < workers:
        raise ValueError("Expected one, two or four training workers")
    FAMILY, DATASET, LATENT = args.model, args.dataset, args.model != "ddim"
    ROOT, DATA, MODEL = args.run, args.data, args.backbone
    DEVICE = torch.device(device)
    rank, world = worker, workers


def engines(state=None, grids=GRIDS, *, testing=False):
    from .grids import engines as build

    return build(FAMILY, MODEL, DEVICE, state, grids, testing=testing)


def horizon(seed):
    return GRIDS[seed % len(GRIDS)]


def budgets(seed):
    # Flooring a uniform continuous draw to bytes gives equal mass to each bin.
    rng = np.random.default_rng([STAGE, seed])
    return tuple(int(2048 * (i + u)) for i, u in enumerate(rng.random(7), 1))


def round_seeds(r):
    if r not in (1, 2):
        raise ValueError("Unknown round")
    return tuple(TEACHERS[168 * (r - 1) : 168 * r])


def shard(seeds):
    return tuple(seeds[rank::world])


def path(name):
    return ROOT / (name + ".pt")


def binding():
    return digest(ROOT / "recipe.json")


def receipt(name):
    return dict(name=name, recipe=binding())


def save(name, value):
    p = path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise FileExistsError(p)
    train.save_record(p, receipt(name), value)


def read(name, device="cpu", mmap=False):
    p = path(name)
    if not mmap:
        return train.load_record(p, receipt(name), device)
    meta = json.loads(p.with_suffix(".json").read_text())
    if meta != dict(binding=receipt(name), sha256=digest(p)):
        raise ValueError(f"Wrong run or damaged record: {name}")
    return torch.load(p, map_location=device, weights_only=True, mmap=True)


def present(name):
    if not path(name).exists():
        return False
    read(name, mmap=True)
    return True


def barrier():
    if dist.is_initialized():
        if dist.get_backend() == "nccl":
            dist.barrier(device_ids=[DEVICE.index])
        else:
            dist.barrier()


def sync_grads(module):
    """Distributed mean. A rank with a missing branch contributes a zero."""
    if world == 1:
        return
    params = [p for p in module.parameters() if p.requires_grad]
    flat = torch.cat(
        [(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params]
    )
    dist.all_reduce(flat)
    flat.div_(world)
    for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = g.view_as(p).clone()


def networks():
    import lpips
    from .metrics import encoder

    return encoder(DEVICE), lpips.LPIPS(net="squeeze").to(DEVICE).eval().requires_grad_(False)


def checkpoint(engine):
    return dict(policy=engine.policy.state_dict(), model=engine.model.state_dict())
