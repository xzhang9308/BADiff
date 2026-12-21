# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""One disposable engineering check on the real grid. No prior BADiff weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch.nn import functional as F

from . import ddim, ldm
from .codec import encode
from .common import CAPS, stage_seed
from .router import TrajectoryModel


def _delivery(image, cap):
    result = encode(image, cap, required=False)
    size = len(result.packet)
    if (result.decoded is not None) != (0 < size <= cap) or size > cap:
        raise ValueError("JPEG XL delivery and byte count disagree")
    return dict(delivered=bool(size), size=size, attempts=result.attempts), result.decoded


def smoke(args, device):
    """Check native generation, five direct byte searches, replay and gradients."""
    device = torch.device(device)
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def key(stage):
        return stage_seed(args.dataset, args.model, args.steps, "smoke-" + stage)

    seed = 20300000 + key("trajectory") % 100000
    builder, policy = (
        (ddim, TrajectoryModel) if args.model == "ddim" else (ldm, ldm.policy_for(args.backbone))
    )
    with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(key("controller"))
        router = Path(tmp) / "model.pt"
        torch.save(policy(args.steps).state_dict(), router)
        engine = builder.build(args.backbone, router, None, args.steps, device, seed=key("joint"))

    frozen = [engine.native.net, engine.policy]
    if args.model != "ddim":
        frozen.append(engine.native.decoder)
    versions = [(p, p._version) for module in frozen for p in module.parameters()]
    if any(m.training for m in frozen) or any(p.requires_grad for p, _ in versions):
        raise ValueError("The backbone, decoder and controller must all be frozen")
    calls = 0

    def count(module, inputs, output):
        nonlocal calls
        calls += 1

    handle = engine.native.net.register_forward_hook(count)
    try:
        target = engine.teacher(seed)
    finally:
        handle.remove()
    if calls != args.steps or target.shape != (1, 3, 256, 256) or not torch.isfinite(target).all():
        raise ValueError("Incomplete native teacher")
    middle = engine.teacher_native(seed) if args.model != "ddim" else target
    checks = []
    chosen = None
    with torch.no_grad():
        for cap in CAPS:
            # Force an early exit at the first legal visit on this untrained policy.
            images, route, frame = engine.generate(seed, cap, lambda *_: True, capture=True)
            replay = engine.replay(frame, seed, cap)
            torch.testing.assert_close(replay, images, rtol=0, atol=1e-4)
            full, _ = _delivery(target, cap)
            adaptive, decoded = _delivery(images[0], cap)
            checks.append(dict(cap=cap, full=full, adaptive=adaptive, **route))
            if chosen is None or decoded is not None:
                chosen = cap, frame, decoded

    # Prefer a real delivery. If every untrained endpoint was rejected, only
    # check gradients of the raw RGB path and report the missing delivery.
    cap, frame, decoded = chosen
    (raw,) = engine.replay(frame, seed, cap)
    output = raw if decoded is None else decoded + (raw - raw.detach())
    F.l1_loss(output, target).backward()
    (0.5 * engine.mid_loss(frame, seed, cap, middle)).backward()
    model = engine.model
    if any(p.grad is None for p in model.parameters()):
        raise ValueError("A trainable parameter is disconnected")
    norms = [float(block.expand.weight.grad.norm()) for block in model.head.blocks]
    norms += [float(film.layers[-1].weight.grad.norm()) for film in model.film]
    if min(norms) <= 0:
        raise ValueError(f"Missing output or FiLM gradient: {norms}")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    torch.optim.AdamW(model.parameters(), lr=1e-4).step()
    if any(p.grad is not None or p._version != version for p, version in versions):
        raise ValueError("Frozen parameters changed")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    report = dict(
        dataset=args.dataset,
        model=args.model,
        steps=args.steps,
        seed=seed,
        teacher_calls=calls,
        budgets=checks,
        replay_verified=True,
        frozen_verified=True,
        gradient_cap=cap,
        gradient_through_delivery=decoded is not None,
        gradient_norm=float(norm),
        head_and_film_norms=norms,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
        seconds=perf_counter() - start,
    )
    print(json.dumps(report, allow_nan=False), flush=True)
    return report
