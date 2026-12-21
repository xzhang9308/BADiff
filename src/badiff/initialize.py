# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Train a two-budget starting point for the five-rate BADiff fit.

The frozen router provides the first stopping decisions. All stages operate
on the same single RGB output and direct JPEG XL search as the final fit.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import ddim, ldm
from .codec import encode
from .common import stage_seed
from .metrics import encoder
from .train import population_distance, projector, stage_seeds

SEEDS = range(13200000, 13200064)
BUDGETS = (10240, 15360)


@dataclass(frozen=True)
class Stage:
    name: str
    head_lr: float
    rate_weight: float
    distribution_weight: float
    epochs: int = 1
    joint: bool = False


FIDELITY = Stage("fidelity", 0.0005, 0.2, 0.0, epochs=2)
SEMANTIC = Stage("semantic", 0.00025, 1.2, 0.0, epochs=2)
DISTRIBUTION = Stage("distribution", 0.00035, 0.35, 0.24, epochs=2)
JOINT = Stage("joint", 0.00006, 0.4, 0.18, joint=True)
REFINE = Stage("refine", 0.00006, 0.4, 1.08, joint=True)


@torch.no_grad()
def _collect(engine, net, seeds, *, cache_head):
    """Capture the same endpoints and teachers for both budgets before updating."""
    latent = hasattr(engine, "teacher_native")
    threshold = 0.0 if latent else -0.5

    def decide(control, pos, calls):
        # First extra feature after the 29 router inputs is its frozen stop logit.
        return bool(control[0, 29] >= threshold)

    rows = []
    for seed in seeds:
        rgb = engine.teacher(seed)
        row = dict(seed=seed, rgb=rgb.cpu(), reference=net((rgb + 1) / 2)[0].flatten(1))
        if latent:
            row["native"] = engine.teacher_native(seed).cpu()
        for cap in BUDGETS:
            # During head-only updates the denoising path is entirely frozen.
            # Retain its final clean tensor, before the RGB pyramid or VQ decoder.
            entry = row[cap] = {}

            def remember(module, inputs, item=entry):
                item["clean"] = inputs[int(latent)].detach().cpu()

            hook = engine.model.head.register_forward_pre_hook(remember) if cache_head else None
            try:
                images, _, frame = engine.generate(seed, cap, decide, capture=True)
            finally:
                if hook is not None:
                    hook.remove()
            torch.testing.assert_close(engine.replay(frame, seed, cap), images, rtol=0, atol=1e-4)
            entry["frame"] = frame
        rows.append(row)
        print(
            "initialization trajectories", engine.horizon, len(rows), "of", len(seeds), flush=True
        )
    return rows


def _log_bytes(policy, image):
    """Use the frozen RGB rate regressor as a differentiable length estimate."""
    rate = policy.rate
    features = (rate.features(image.float()) - rate.center) / rate.scale.clamp_min(1e-6)
    return rate.regressor(features).flatten().mean()


def _head_output(engine, row, cap):
    entry = row[cap]
    clean = entry["clean"].to(engine.native.device)
    return engine._readout(clean, entry["frame"]["pos"], cap)[0]


@torch.no_grad()
def _hard_slots(engine, rows, count):
    """Replay the most rate-constrained seeds once more at both budgets."""
    scores = [
        max(
            float(_log_bytes(engine.policy, _head_output(engine, row, c))) - math.log(c)
            for c in BUDGETS
        )
        for row in rows
    ]
    return sorted(sorted(range(len(rows)), key=scores.__getitem__, reverse=True)[:count])


def _loss(stage, image, policy, cap, target, reference, net, metric, projection, bank, slot):
    delivery = encode(image, cap)
    decoded = delivery.decoded
    estimate = _log_bytes(policy, image)
    # Actual packet length in the forward pass. Gradients follow the frozen rate model.
    margin = 1.0 if stage.joint else 0.97
    gap = estimate - estimate.detach() + math.log(len(delivery.packet) / (margin * cap))
    fidelity = metric(decoded, target).mean() + 0.5 * F.l1_loss(decoded, target)
    if stage == FIDELITY:
        return fidelity + stage.rate_weight * F.relu(gap).square()
    feature = net((decoded + 1) / 2)[0].flatten(1)
    semantic = 1 - F.cosine_similarity(feature, reference).mean()
    pressure = F.softplus(10 * (gap + (0.04 if stage.joint else 0.0))) / 10
    loss = fidelity + 1.5 * semantic + stage.rate_weight * pressure
    if stage.distribution_weight:
        center, basis = projection
        value = ((feature - center) @ basis)[0]
        _, distance = population_distance(value, bank, slot)
        loss = loss + stage.distribution_weight * distance
        bank[slot] = value.detach()
    return loss


def _fit(stage, engine, rows, net, metric, projection, seed, hard=()):
    """One optimizer step per seed, averaging the two budgets on this grid."""
    model = engine.model
    slots = list(range(len(rows)))
    groups = [dict(params=model.head.parameters(), lr=stage.head_lr)]
    if stage.joint:
        groups.insert(0, dict(params=model.film.parameters(), lr=0.0005))
    optimizer = torch.optim.AdamW(groups)
    rng = np.random.default_rng(seed)
    banks = {}
    if stage.distribution_weight:
        center, basis = projection
        initial = (torch.cat([row["reference"] for row in rows]) - center) @ basis
        banks = {cap: initial.clone() for cap in BUDGETS}
    weight = 1.0 / len(BUDGETS)
    for epoch in range(stage.epochs):
        order = [*slots, *hard]
        if stage.distribution_weight or epoch:
            order = rng.permutation(order).tolist()
        for index, slot in enumerate(order):
            optimizer.zero_grad(set_to_none=True)
            row = rows[slot]
            target = row["rgb"].to(engine.native.device)
            for cap in BUDGETS:
                if stage.joint:
                    frame = row[cap]["frame"]
                    mid = engine.mid_loss(frame, row["seed"], cap, row.get("native", target))
                    (0.5 * weight * mid).backward()
                    (image,) = engine.replay(frame, row["seed"], cap)
                else:
                    image = _head_output(engine, row, cap)
                loss = _loss(
                    stage,
                    image,
                    engine.policy,
                    cap,
                    target,
                    row["reference"],
                    net,
                    metric,
                    projection,
                    banks.get(cap),
                    slot,
                )
                (weight * loss).backward()
            if epoch == index == 0:
                # Zero output projections initially block gradients to earlier layers.
                blocks = [block.expand for block in model.head.blocks]
                if stage.joint:
                    blocks.extend(film.layers[-1] for film in model.film)
                for block in blocks:
                    if block.weight.grad is None or not block.weight.grad.abs().max() > 0:
                        raise ValueError(
                            f"Missing output gradient during {stage.name} initialization"
                        )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        print("initialization", stage.name, epoch + 1, "updates", len(order), flush=True)


def initialize(model, backbone, router, real, output, device, steps, dataset):
    """Fit the initial FiLM and readout for this dataset, backbone and grid."""
    import lpips

    path = output / "initial.pt"
    if path.exists():
        raise FileExistsError(path)
    if real.shape != (2048, 2048):
        raise ValueError("Expected 2048 real training features")
    device = torch.device(device)

    def seed(stage):
        return stage_seed(dataset, model, steps, "initialize-" + stage)

    builder = ddim if model == "ddim" else ldm
    engine = builder.build(backbone, router, None, steps, device, seed=seed("weights"))
    net = encoder(device)
    metric = lpips.LPIPS(net="squeeze").to(device).eval().requires_grad_(False)
    projection = tuple(t.to(device) for t in projector(real.cpu(), 16))
    seeds = stage_seeds(SEEDS, seed("trajectories"), dataset, model, steps)
    rows = _collect(engine, net, seeds, cache_head=True)
    for stage in (FIDELITY, SEMANTIC):
        _fit(stage, engine, rows, net, metric, projection, seed(stage.name))
    hard = _hard_slots(engine, rows, 4 if model == "ddim" else 18)
    for stage in (DISTRIBUTION, JOINT):
        _fit(stage, engine, rows, net, metric, projection, seed(stage.name), hard)
    if model == "ddim":
        _fit(REFINE, engine, rows, net, metric, projection, seed("refine"), hard)
        # Re-capture with the fitted FiLM on exactly the same deployment grid.
        del rows
        rows = _collect(engine, net, seeds, cache_head=False)
        _fit(REFINE, engine, rows, net, metric, projection, seed("recapture"))
    with path.open("xb") as stream:
        torch.save(engine.model.state_dict(), stream)
    return path
