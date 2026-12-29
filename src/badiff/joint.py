# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Shared-grid initialization, frozen-route collection and joint FiLM/readout fitting."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from . import initialize as init, shared as run
from .calibration import decision
from .codec import encode
from .common import GRIDS, STAGE
from .parallel_codec import cpu_input, encode_cpu, on_device, workers
from .shared import (
    INIT,
    TAIL,
    barrier,
    budgets,
    checkpoint,
    engines,
    horizon,
    networks,
    present,
    read,
    save,
    shard,
    sync_grads,
)
from .train import population_distance, rates


def _initial_rule(engine):
    # The pooled observation has 29 entries before the frozen stop logit.
    threshold = 0.0 if hasattr(engine, "teacher_native") else -0.5
    return lambda control, pos, calls: bool(control[0, 29] >= threshold)


def _feature(net, image):
    return net((image + 1) / 2)[0].flatten(1)


def _branch(engine, seed, cap, stop, cache_head, entry):
    def remember(module, inputs):
        # A latent head receives the native backbone before its decoder input.
        entry["clean"] = inputs[1 if hasattr(engine, "teacher_native") else 0].detach().cpu()

    hook = engine.model.head.register_forward_pre_hook(remember) if cache_head else None
    try:
        images, _, frame = engine.generate(seed, cap, stop, capture=True)
    finally:
        if hook is not None:
            hook.remove()
    torch.testing.assert_close(engine.replay(frame, seed, cap), images, rtol=0, atol=1e-4)
    entry["frame"] = frame
    return images[0]


def _teacher_row(engine, seed, net):
    rgb = engine.teacher(seed)
    row = dict(seed=seed, caps=budgets(seed), rgb=rgb.cpu(), reference=_feature(net, rgb).cpu())
    if hasattr(engine, "teacher_native"):
        row["native"] = engine.teacher_native(seed).cpu()
    return row


def _mid_target(engine, row, target):
    return row["native"].to(run.DEVICE) if hasattr(engine, "teacher_native") else target


@torch.no_grad()
def _collect(engine, seed, stop, net, cache_head):
    """Keep generation, replay, and Inception in the caller, never on worker threads."""
    row = _teacher_row(engine, seed, net)
    caps = row["caps"]
    # One seed bounds the queue to seven CPU images, independent of the dataset size.
    with ThreadPoolExecutor(max_workers=min(len(caps), workers())) as pool:
        jobs = {}
        for cap in caps:
            entry = row[cap] = {}
            raw = _branch(engine, seed, cap, stop, cache_head, entry)
            jobs[cap] = pool.submit(encode_cpu, cpu_input(raw), cap, required=False)
        for cap in caps:
            packet = on_device(jobs[cap].result(), engine.native.device)
            row[cap].update(
                feature=None if packet.decoded is None else _feature(net, packet.decoded)[0].cpu(),
                size=len(packet.packet),
            )
    return row


def _capture(folder, seeds, views, net, stop=None):
    rules = {
        n: _initial_rule(views[n]) if stop is None else decision(stop, n, run.DEVICE) for n in GRIDS
    }
    for i, seed in enumerate(shard(seeds), 1):
        key = f"{folder}/{seed}"
        if not present(key):
            n = horizon(seed)
            row = _collect(views[n], seed, rules[n], net, folder == "init")
            save(key, row)
            missing = [c for c in row["caps"] if row[c]["feature"] is None]
            print(folder, run.rank, i, n, seed, "undelivered", missing, flush=True)
            del row
    barrier()


def _load(folder, seed):
    row = read(f"{folder}/{seed}")
    if row["seed"] != seed or row["caps"] != budgets(seed):
        raise ValueError("Mixed trajectory identity mismatch")
    for cap in row["caps"]:
        entry = row[cap]
        if entry["frame"]["horizon"] != horizon(seed):
            raise ValueError("Mixed trajectory grid mismatch")
        if not 0 <= entry["size"] <= cap or (entry["feature"] is None) != (entry["size"] == 0):
            raise ValueError("Invalid captured delivery")
    return row


class Bank:
    """One rate interval on one rank. Failed deliveries carry no decoded features."""

    def __init__(self, count, center, basis):
        self.center, self.basis = center, basis
        self.values = basis.new_zeros(count, basis.shape[1])
        self.valid = torch.zeros(count, dtype=torch.bool, device=basis.device)

    def project(self, feature):
        return (feature - self.center) @ self.basis

    def update(self, slot, feature):
        if feature is None:
            self.valid[slot] = False
            return
        self.values[slot] = self.project(feature.detach())
        self.valid[slot] = True

    def distance(self, slot, feature):
        # Place the current sample last to avoid counting a stale row twice.
        self.valid[slot] = False
        others = self.values[self.valid]
        current = self.project(feature)
        self.values[slot] = current.detach()
        self.valid[slot] = True
        if not len(others):
            return current.new_zeros(())
        bank = torch.cat((others, current.detach()[None]))
        return population_distance(current, bank, len(others))[1]


def _loss(engine, stage, image, cap, target, reference, net, metric, bank, slot):
    packet = encode(image, cap, required=False)
    decoded = packet.decoded
    if decoded is None:
        if bank is not None:
            bank.update(slot, None)
        # There is no JPEG XL image on a miss. Use raw fidelity and the frozen
        # rate predictor, without introducing fictitious LPIPS or FID features.
        pressure = F.softplus(init._log_bytes(engine.policy, image) - math.log(cap))
        return 1.5 + pressure + 0.5 * F.l1_loss(image, target), False
    if not 0 < len(packet.packet) <= cap:
        raise ValueError("Invalid JPEG XL delivery")
    loss = metric(decoded, target).mean() + 0.5 * F.l1_loss(decoded, target)
    if stage is not None:
        estimate = init._log_bytes(engine.policy, image)
        margin = 1.0 if stage.joint else 0.97
        gap = estimate - estimate.detach() + math.log(len(packet.packet) / (margin * cap))
        if stage == init.FIDELITY:
            return loss + stage.rate_weight * F.relu(gap).square(), True
        pressure = F.softplus(10 * (gap + (0.04 if stage.joint else 0.0))) / 10
        loss = loss + stage.rate_weight * pressure
    feature = _feature(net, decoded)
    loss = loss + 1.5 * (1 - F.cosine_similarity(feature, reference).mean())
    if bank is not None:
        weight = 1.08 if stage is None else stage.distribution_weight
        loss = loss + weight * bank.distance(slot, feature[0])
    return loss, True


def _banks(folder, seeds, bins):
    center, basis = read("basis", run.DEVICE)
    banks = {b: Bank(len(seeds), center, basis) for b in bins}
    for slot, seed in enumerate(seeds):
        row = _load(folder, seed)
        for b, bank in banks.items():
            feature = row[row["caps"][b]]["feature"]
            if feature is not None:
                bank.update(slot, feature.to(run.DEVICE))
    return banks


@torch.no_grad()
def _hard_slots(views):
    # Per 32 seeds on each grid, repeat nine latent or two pixel examples.
    count = 9 if hasattr(views[GRIDS[0]], "teacher_native") else 2
    scores = {n: [] for n in GRIDS}
    for i, seed in enumerate(INIT):
        view = views[horizon(seed)]
        row = _load("init", seed)
        score = max(
            float(init._log_bytes(view.policy, init._head_output(view, row, cap))) - math.log(cap)
            for cap in row["caps"]
        )
        scores[horizon(seed)].append((score, i))
    return [i for group in scores.values() for _, i in sorted(group, reverse=True)[:count]]


def _fit(views, net, metric, folder, seeds, stage, hard=()):
    """One global update per seed. Split its seven budget branches across GPUs."""
    label = "joint" if stage is None else folder + "-" + stage.name
    model = views[GRIDS[0]].model
    replay = stage is None or stage.joint
    model.head.requires_grad_(True)
    model.film.requires_grad_(replay)
    groups = [dict(params=model.head.parameters(), lr=stage.head_lr if stage else 0.00003)]
    if replay:
        groups.insert(0, dict(params=model.film.parameters(), lr=0.0005))
    opt = torch.optim.AdamW(groups)
    count = len(budgets(seeds[0]))
    bins = range(run.rank, count, run.world)
    # After the rank mean, all seven rate branches carry equal weight.
    weight = run.world / count
    banks = _banks(folder, seeds, bins) if stage is None or stage.distribution_weight else {}
    slots = [*range(len(seeds)), *hard]
    for epoch in range(1 if stage is None else stage.epochs):
        order = np.random.default_rng([STAGE, len(seeds), epoch]).permutation(slots).tolist()
        missed = [0] * count
        for idx, slot in enumerate(order):
            seed = seeds[slot]
            engine = views[horizon(seed)]
            row = _load(folder, seed)
            target = row["rgb"].to(run.DEVICE)
            if replay:
                mid_target = _mid_target(engine, row, target)
            reference = row["reference"].to(run.DEVICE)
            if stage is None:
                for group, lr in zip(opt.param_groups, rates(idx, len(seeds)), strict=True):
                    group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            for b in bins:
                cap = row["caps"][b]
                if replay:
                    frame = row[cap]["frame"]
                    (0.5 * weight * engine.mid_loss(frame, seed, cap, mid_target)).backward()
                    (image,) = engine.replay(frame, seed, cap)
                else:
                    image = init._head_output(engine, row, cap)
                loss, delivered = _loss(
                    engine, stage, image, cap, target, reference, net, metric, banks.get(b), slot
                )
                missed[b] += int(not delivered)
                (weight * loss).backward()
                del loss, image
            sync_grads(model)
            if idx == 0:
                blocks = [model.head, *model.film] if replay else [model.head]
                for block in blocks:
                    if not any(
                        p.grad is not None and p.grad.abs().max() > 0 for p in block.parameters()
                    ):
                        raise ValueError(f"Missing {label} gradients")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if run.rank == 0 and (idx + 1) % 16 == 0:
                print(label, epoch + 1, idx + 1, "/", len(order), "norm", float(norm), flush=True)
        print(
            label,
            "rank",
            run.rank,
            "epoch",
            epoch + 1,
            "failed-by-band",
            {b: missed[b] for b in bins},
            flush=True,
        )


def _publish(name, views):
    if run.rank == 0:
        save(name, checkpoint(views[GRIDS[0]]))
    barrier()


def initialize():
    if present("initial"):
        return
    net, metric = networks()
    if not present("init-refine"):
        if run.rank == 0 and not present("init-start"):
            save("init-start", checkpoint(engines(read("route2"))[GRIDS[0]]))
        barrier()
        views = engines(read("init-start"))
        _capture("init", INIT, views, net)
        for stage in (init.FIDELITY, init.SEMANTIC):
            _fit(views, net, metric, "init", INIT, stage)
        if run.rank == 0 and not present("init-hard"):
            save("init-hard", _hard_slots(views))
        barrier()
        hard = read("init-hard")
        for stage in (init.DISTRIBUTION, init.JOINT):
            _fit(views, net, metric, "init", INIT, stage, hard)
        if hasattr(views[GRIDS[0]], "teacher_native"):
            # Retain the fitted FiLM. Restore this run's identical, zero-residual
            # decoder head on all ranks before calibrating the latent model.
            start = read("init-start")["model"]
            head = {k[5:]: v for k, v in start.items() if k.startswith("head.")}
            views[GRIDS[0]].model.head.load_state_dict(head, strict=True)
            _publish("initial", views)
            return
        _fit(views, net, metric, "init", INIT, init.REFINE, hard)
        _publish("init-refine", views)
        del views
    views = engines(read("init-refine"))
    _capture("refresh", INIT, views, net)
    _fit(views, net, metric, "refresh", INIT, init.REFINE)
    _publish("initial", views)


def capture():
    net, _ = networks()
    _capture("tail", TAIL, engines(read("initial")), net, read("stop"))


def fit():
    if present("joint"):
        return
    net, metric = networks()
    views = engines(read("initial"))
    _fit(views, net, metric, "tail", TAIL, None)
    _publish("joint", views)
