# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Pair full trajectories with budget-conditioned routes and JPEG XL observations."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.nn import functional as F

from . import bootstrap as boot, shared as run, train
from .metrics import encoder, real_features
from .probe import codec_sample
from .parallel_codec import cpu_input, encode_cpu, on_device, workers
from .shared import TEACHERS, barrier, budgets, engines, horizon, present, save, shard


def measure(pixels, blurred, seed, cap):
    return (
        boot._fixed_bytes(pixels),
        codec_sample(None, pixels, seed, cap)[0]["visual_bytes"],
        codec_sample(None, blurred, seed, cap)[0]["visual_bytes"],
    )


@torch.no_grad()
def submit(pool, native, seed):
    clean, _ = boot._trajectory(native, seed)
    rgb_teacher = boot._decode(native, clean)
    pair = dict(
        full_native=clean[0].to("cpu", torch.float16), full_rgb=boot._bytes(rgb_teacher), budgets={}
    )
    raw_teacher = cpu_input(rgb_teacher)
    j = ((seed - TEACHERS.start) // 7) % 7
    caps = [budgets(seed)[i] for i in (j, (j + 3) % 7)]
    packets = [(c, pool.submit(encode_cpu, raw_teacher, c, required=False)) for c in caps]
    samples, probes = [], []
    for cap in caps:
        _, captures = boot._trajectory(native, seed, cap)
        if len(captures) != len(boot.ANCHORS) or captures[-1][0] != 1:
            raise ValueError("Incomplete sparse observations")
        for p, x in captures:
            raw = boot._bytes(boot._decode(native, x[None].to(run.DEVICE, torch.float32)))
            rgb = boot._rgb([raw], run.DEVICE)
            smooth = F.avg_pool2d(F.pad(rgb, (2, 2, 2, 2), mode="replicate"), 5, 1)
            pixels = raw.permute(1, 2, 0).numpy()
            blurred = boot._bytes(smooth).permute(1, 2, 0).numpy()
            probes.append(pool.submit(measure, pixels, blurred, seed, cap))
            samples.append((seed, cap, p, x, raw))
    return seed, pair, samples, packets, probes


def resolve(task):
    seed, pair, samples, packets, probes = task
    failures = []
    for cap, future in packets:
        delivery = on_device(future.result(), run.DEVICE)
        if delivery.decoded is None:
            failures.append(cap)
        else:
            pair["budgets"][cap] = boot._bytes(delivery.decoded)
    return dict(
        seed=seed,
        steps=horizon(seed),
        pair=pair,
        samples=samples,
        lengths=[p.result() for p in probes],
        failed_caps=failures,
    )


def pipeline(views, seeds):
    # Never retain more than two teachers (44 CPU tasks) in one worker.
    with ThreadPoolExecutor(max_workers=workers()) as pool:
        queue = deque()
        for seed in seeds:
            queue.append(submit(pool, views[horizon(seed)].native, seed))
            if len(queue) == 2:
                yield resolve(queue.popleft())
        while queue:
            yield resolve(queue.popleft())


def collect():
    if run.rank == 0 and not present("basis"):
        net = encoder(run.DEVICE)
        features = real_features(run.DATA / "train", 2048, net, run.DEVICE)
        save("basis", train.projector(features.cpu(), 16))
        del net, features
    barrier()
    remaining = [s for s in shard(TEACHERS) if not present(f"teachers/{s}")]
    if not remaining:
        return
    views = engines()
    expected = views[100].native.initial(TEACHERS.start).shape[1:]
    for seed, row in zip(remaining, pipeline(views, remaining), strict=True):
        pair = row["pair"]
        if (
            (row["seed"], row["steps"]) != (seed, horizon(seed))
            or pair["full_native"].shape != expected
            or not torch.isfinite(pair["full_native"]).all()
            or pair["full_rgb"].shape != (3, 256, 256)
            or len(row["samples"]) != 2 * len(boot.ANCHORS)
            or len(row["lengths"]) != len(row["samples"])
            or not all(min(lengths) > 0 for lengths in row["lengths"])
        ):
            raise ValueError(f"Incomplete teacher record for seed {seed}")
        save(f"teachers/{seed}", row)
        print(
            "teacher", run.rank, seed, row["steps"], "failed probes", row["failed_caps"], flush=True
        )
