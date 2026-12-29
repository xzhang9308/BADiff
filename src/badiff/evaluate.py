# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Compare BADiff with full sampling at the same seeds and JPEG XL budgets."""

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
from .metrics import DIMS, FidReference, encoder, paired_fid, real_features
from .train import bind, load_record, save_record, write_json

START = 19300000
REQUESTS = 2048
REFERENCE = 4096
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


def _isolated_measure(engine, rule, net, seed, device):
    """Retry all ten requests together when another process shares this GPU."""
    if device.type != "cuda":
        return measure(engine, rule, net, seed, device, timing=True)
    discarded = 0
    while True:
        other = _other_processes(device)
        if not other:
            times, features = measure(engine, rule, net, seed, device, timing=True)
            other = _other_processes(device)
            if not other:
                times["discarded"] = discarded
                return times, features
            discarded += 1
        print("Waiting for exclusive", device, "seed", seed, "other PIDs", other, flush=True)
        sleep(10)


def _generate(engine, rule, seed, cap, now):
    """Count U-Net or DiT forwards independently of the controller's exit position."""
    calls = 0

    def count(module, inputs):
        nonlocal calls
        calls += 1

    hook = engine.native.net.register_forward_pre_hook(count)
    try:
        start = now()
        if cap is None:
            raw = engine.teacher(seed)
            expected = pos = engine.horizon
        else:
            (raw,), route, _ = engine.generate(seed, cap, rule)
            expected, pos = route["calls"], route["pos"]
        elapsed = now() - start
    finally:
        hook.remove()
    if not 0 < calls == expected <= pos <= engine.horizon:
        raise ValueError("Inconsistent denoising forward count")
    return raw, calls, elapsed


@torch.inference_mode()
def measure(engine, rule, net, seed, device, *, timing=False):
    """Run both arms on one device, sharing only the uncompressed full endpoint."""

    def now():
        if not timing:
            return 0.0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    order = [(cap, arm) for cap in CAPS for arm in ARMS]
    Random(seed).shuffle(order)
    records = {str(c): {} for c in CAPS}
    frames = {}
    full = None
    for cap, arm in order:
        key = str(cap)
        if arm == "badiff":
            raw, calls, generation = _generate(engine, rule, seed, cap, now)
            frames["raw_" + key] = raw
        else:
            # Charge the entire full trajectory to each independently encoded image.
            if full is None:
                full = _generate(engine, rule, seed, None, now)
            raw, calls, generation = full
            frames["native"] = raw
        rendered = now()
        delivery = encode(raw, cap, required=False)
        coding = now() - rendered
        size = len(delivery.packet)
        if size > cap or (size == 0) != (delivery.decoded is None):
            raise ValueError("Invalid packet or delivery outside budget")
        row = dict(calls=calls, bytes=size, attempts=delivery.attempts)
        if timing:
            row.update(generation=generation, coding=coding, seconds=generation + coding)
        records[key][arm] = row
        if delivery.decoded is not None:
            frames[arm + "_" + key] = delivery.decoded

    features = {}
    for name, image in frames.items():
        feature = net((image.float() + 1) / 2)[0].flatten().cpu().clone()
        if feature.shape != (DIMS,) or not torch.isfinite(feature).all():
            raise ValueError("Invalid Inception feature")
        features[name] = feature
    return records, features


def summarize(samples, cap, ref):
    """Pair FID by delivered seed. Count all denoising work, including failures."""
    key = str(cap)

    def features(label):
        return {s: np.asarray(vec[label]) for s, (_, vec) in samples.items() if label in vec}

    paired = []
    for seed, (record, vec) in samples.items():
        for arm in ARMS:
            item = record[key][arm]
            size, calls = item["bytes"], item["calls"]
            if not 0 <= size <= cap or (size > 0) != (arm + "_" + key in vec):
                raise ValueError("Inconsistent delivery or byte budget")
            if type(calls) is not int or calls <= 0:
                raise ValueError("Expected a positive denoising call count")
        if all(record[key][arm]["bytes"] for arm in ARMS):
            paired.append(seed)

    arms = {}
    for arm in ARMS:
        items = [r[key][arm] for r, _ in samples.values()]
        matched = [samples[s][0][key][arm] for s in paired]
        delivered = sum(item["bytes"] > 0 for item in items)
        arms[arm] = dict(
            calls=fmean(item["calls"] for item in items),
            paired_calls=fmean(item["calls"] for item in matched) if matched else None,
            actual_bpp=fmean(item["bytes"] for item in matched) / 8192 if matched else None,
            delivered=delivered,
            delivery_rate=delivered / len(items),
        )

    delta = arms["badiff"]["calls"] - arms["full"]["calls"]
    return dict(
        target_bpp=cap / 8192,
        requests=len(samples),
        arms=arms,
        delta_calls=delta,
        calls_percent=100 * delta / arms["full"]["calls"],
        **paired_fid(
            ref,
            features("raw_" + key),
            features("native"),
            features("badiff_" + key),
            features("full_" + key),
        ),
    )


def stats(samples, cap, ref):
    result = summarize(samples, cap, ref)
    arms = result["arms"]
    times = {}
    for arm in ARMS:
        vals = [r[str(cap)][arm] for r, _ in samples.values()]
        times[arm] = np.array([[r["generation"], r["seconds"]] for r in vals])
        for k in ("generation", "coding", "seconds"):
            arms[arm][k] = fmean(r[k] for r in vals)

    # Resample whole paired requests, including codec rejections. Retain both
    # columns together and use the same resampling indices at each budget.
    rng = np.random.default_rng(START)
    ratios = []
    for _ in range(16):
        indices = rng.integers(len(samples), size=(256, len(samples)))
        ratios.append(times["full"][indices].mean(1) / times["badiff"][indices].mean(1))
    boot = np.concatenate(ratios)
    result.update(
        speedup=arms["full"]["seconds"] / arms["badiff"]["seconds"],
        generation_speedup=arms["full"]["generation"] / arms["badiff"]["generation"],
        speedup_95=np.percentile(boot[:, 1], [2.5, 97.5]).tolist(),
        generation_speedup_95=np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
    )
    return result


def _barrier():
    if dist.is_initialized():
        dist.barrier()


def collect(args, engine, rule, device, milestones, *, timing):
    """Shard by seed, then reduce only verified records in ascending seed order."""
    if engine.horizon != args.steps:
        raise ValueError("The evaluation step count differs from the sampler")
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    protocol = dict(
        identity=args.identity,
        dataset=args.dataset,
        model=args.model,
        steps=args.steps,
        start=START,
        caps=list(CAPS),
        reference=REFERENCE,
        timing=timing,
    )
    root = args.checkpoint / ("eval.samples" if timing else "quality")
    manifest = root / "protocol.json"
    if timing:
        protocol.update(workers=world, requests_per_rate=REQUESTS)
    if rank == 0:
        resume = not timing or args.resume
        root.mkdir(parents=True, exist_ok=resume)
        bind(manifest, protocol, resume)
        output = args.checkpoint / "eval.json"
        if timing and output.exists():
            old = json.loads(output.read_text())
            if not resume or old["source"] != digest(manifest):
                raise ValueError("Mismatched timing summary")
    _barrier()
    if json.loads(manifest.read_text()) != protocol:
        raise ValueError("Inconsistent evaluation inputs across ranks")
    source = digest(manifest)
    net = encoder(device)
    if rank == 0:
        reference = FidReference(real_features(args.reference, REFERENCE, net, device))
        samples = {}
    if timing:
        # Untimed warmup strictly outside the evaluation seed interval.
        measure(engine, rule, net, START + 4096 + rank, device)
    _barrier()
    previous = 0
    for count in milestones:
        seeds = range(START + previous, START + count)
        for i, seed in enumerate(seeds[rank::world], 1):
            path = root / f"{seed}.pt"
            if not path.exists():
                sample = (_isolated_measure if timing else measure)(engine, rule, net, seed, device)
                save_record(path, dict(source=source, seed=seed), sample)
            if i % 16 == 0:
                print(f"rank {rank} completed seed {seed}", flush=True)
        _barrier()
        if rank == 0:
            for seed in seeds:
                path = root / f"{seed}.pt"
                samples[seed] = load_record(path, dict(source=source, seed=seed))
            summarize_rate = stats if timing else summarize
            rates = [summarize_rate(samples, cap, reference) for cap in CAPS]
            path = output if timing else root / f"fid-{count}.json"
            write_json(path, dict(**protocol, source=source, requests=count, rates=rates))
            print(
                "Wrote",
                path,
                "paired FID deltas",
                [r["paired"]["delta"] for r in rates],
                flush=True,
            )
        _barrier()
        previous = count


def run(args, engine, rule, device):
    """Evaluate on exclusive GPUs with synchronized generation and codec timing."""
    collect(args, engine, rule, device, (REQUESTS,), timing=True)
