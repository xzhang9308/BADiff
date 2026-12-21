# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Paired full-sampling and BADiff evaluation. Measure every request."""

import json
import os
import subprocess
from random import Random
from statistics import fmean
from time import perf_counter, sleep

import numpy as np
import torch
import torch.distributed as dist

from .codec import encode
from .common import CAPS, digest
from .metrics import FidReference, encoder, paired_fid, real_features
from .train import bind, load_record, save_record, write_json

START = 19300000
ARMS = ("badiff", "full")


def _other_processes(device):
    """Resolve the rank's physical GPU and verify our process owns a context."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu = visible.split(",")[device.index].strip() if visible else str(device.index)
    output = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=30,
    )
    pids = {int(line) for line in output.splitlines() if line.strip()}
    if os.getpid() not in pids:
        raise RuntimeError(f"Cannot verify evaluation process on GPU {gpu}")
    return sorted(pids - {os.getpid()})


def _isolated_measure(engine, decide, net, seed, device):
    """Retry all ten requests together when another process shares this GPU."""
    if device.type != "cuda":
        return measure(engine, decide, net, seed, device)
    discarded = 0
    while True:
        other = _other_processes(device)
        if not other:
            times, features = measure(engine, decide, net, seed, device)
            other = _other_processes(device)
            if not other:
                times["discarded"] = discarded
                return times, features
            discarded += 1
        print("Waiting for exclusive", device, "seed", seed, "other PIDs", other, flush=True)
        sleep(10)


@torch.inference_mode()
def measure(engine, decide, net, seed, device):
    def now():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    order = [(cap, arm) for cap in CAPS for arm in ARMS]
    Random(seed).shuffle(order)
    times = {str(c): {} for c in CAPS}
    frames = {}
    for cap, arm in order:
        key = str(cap)
        if arm == "badiff":
            start = now()
            (raw,), route, _ = engine.generate(seed, cap, decide)
            rendered = now()
            generation = rendered - start
            calls = route["calls"]
        else:
            # Run the full teacher once and charge its entire cost to each budget.
            if "native" not in frames:
                start = now()
                frames["native"] = engine.teacher(seed)
                full_time = now() - start
            raw = frames["native"]
            generation = full_time
            calls = engine.horizon
            rendered = now()
        delivery = encode(raw, cap, required=False)
        coding = now() - rendered
        times[key][arm] = dict(
            generation=generation,
            coding=coding,
            seconds=generation + coding,
            calls=calls,
            bytes=len(delivery.packet),
            attempts=delivery.attempts,
        )
        if arm == "badiff":
            frames["raw_" + key] = raw
        if delivery.decoded is not None:
            frames[arm + "_" + key] = delivery.decoded
    features = {
        name: net((image.float() + 1) / 2)[0].flatten().cpu().clone()
        for name, image in frames.items()
    }
    return times, features


def interval(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def stats(samples, cap, ref):
    def features(label):
        return {s: np.asarray(vec[label]) for s, (_, vec) in samples.items() if label in vec}

    b = str(cap)
    arms, times = {}, {}
    for name in ARMS:
        vals = [r[b][name] for r, _ in samples.values()]
        times[name] = np.array([[r["generation"], r["seconds"]] for r in vals])
        summary = {k: fmean(r[k] for r in vals) for k in ("generation", "coding", "seconds")}
        summary["calls"] = fmean(r["calls"] for r in vals)
        bpp = [r["bytes"] * 8 / 256**2 for r in vals if r["bytes"]]
        arms[name] = dict(**summary, actual_bpp=fmean(bpp) if bpp else None, delivered=len(bpp))

    # Resample whole paired requests, including codec rejections. Retain both
    # columns together and use the same resampling indices at each budget.
    rng = np.random.default_rng(START)
    ratios = []
    for _ in range(16):
        indices = rng.integers(len(samples), size=(256, len(samples)))
        ratios.append(times["full"][indices].mean(1) / times["badiff"][indices].mean(1))
    boot = np.concatenate(ratios)
    result = dict(
        arms=arms,
        target_bpp=cap * 8 / 256**2,
        requests=len(samples),
        speedup=arms["full"]["seconds"] / arms["badiff"]["seconds"],
        generation_speedup=arms["full"]["generation"] / arms["badiff"]["generation"],
        speedup_95=interval(boot[:, 1]),
        generation_speedup_95=interval(boot[:, 0]),
        **paired_fid(
            ref,
            features("raw_" + b),
            features("native"),
            features("badiff_" + b),
            features("full_" + b),
        ),
    )

    paired = result["paired"]
    delta = paired["delta"]
    result["both_improved"] = None if delta is None else delta < 0 and result["speedup"] > 1
    interval_fid = paired.get("paired_jackknife_95")
    result["fid_uncertain"] = interval_fid is None or bool(interval_fid[0] <= 0 <= interval_fid[1])
    result["speedup_uncertain"] = result["speedup_95"][0] <= 1 <= result["speedup_95"][1]
    return result


def evaluate(engine, decide, args, device, world, rank):
    """Keep one atomic CPU record per paired seed, independent of rank progress."""
    if engine.horizon != args.steps or not 2 <= args.count <= 2048:
        raise ValueError("Invalid evaluation grid or sample count")
    root = args.output.with_suffix(".samples")
    manifest = root / "evaluation.json"
    protocol = dict(
        identity=args.identity,
        dataset=args.dataset,
        model=args.model,
        steps=args.steps,
        requests_per_rate=args.count,
        start=START,
        workers=world,
        caps=list(CAPS),
        checkpoint=digest(args.checkpoint / "config.json"),
    )
    if rank == 0:
        root.mkdir(parents=True, exist_ok=args.resume)
        bind(manifest, protocol, args.resume)
        if args.output.exists():
            old = json.loads(args.output.read_text())
            if not args.resume or old["evaluation_manifest"] != digest(manifest):
                raise ValueError("Mismatched evaluation summary")
    if world > 1:
        dist.barrier()
    if json.loads(manifest.read_text()) != protocol:
        raise ValueError("Inconsistent evaluation inputs across ranks")
    source = digest(manifest)
    net = encoder(device)
    if rank == 0:
        reference = FidReference(real_features(args.reference, 4096, net, device))
    # One untimed warmup per rank, strictly outside the test interval.
    measure(engine, decide, net, START + 4096 + rank, device)
    if world > 1:
        dist.barrier()
    seeds = range(START, START + args.count)
    for i, seed in enumerate(seeds[rank::world], 1):
        path = root / f"{seed}.pt"
        if not (args.resume and path.exists()):
            sample = _isolated_measure(engine, decide, net, seed, device)
            save_record(path, dict(source=source, seed=seed), sample)
        if i % 16 == 0:
            print(f"rank {rank} completed {i} seeds", flush=True)
    if world > 1:
        dist.barrier()
    if rank != 0:
        return
    # Re-open the exact expected seed set, verifying provenance and file hashes.
    # No GPU tensors or distributed object gathering are needed for aggregation.
    samples = {s: load_record(root / f"{s}.pt", dict(source=source, seed=s)) for s in seeds}
    results = dict(
        **protocol,
        evaluation_manifest=source,
        rates=[stats(samples, c, reference) for c in CAPS],
    )
    write_json(args.output, results)
    print(f"Wrote {args.output}", flush=True)
