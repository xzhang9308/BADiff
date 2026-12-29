# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Pixel or latent bootstrap from disjoint examples and one global prior."""

import torch
import torch.distributed as dist
from torch.nn import functional as F

from . import bootstrap as boot, shared as run
from .common import GRIDS, STAGE
from .shared import (
    TEACHERS,
    barrier,
    budgets,
    engines,
    horizon,
    networks,
    present,
    read,
    save,
    shard,
    sync_grads,
)


def examples(seeds, native_shape):
    pairs, samples, lengths = {}, [], []
    for seed in seeds:
        item = read(f"teachers/{seed}", mmap=True)
        if (item["seed"], item["steps"]) != (seed, horizon(seed)):
            raise ValueError("Wrong teacher identity")
        allowed = budgets(seed)
        pair = item["pair"]
        if pair["full_native"].shape != native_shape or pair["full_rgb"].shape != (3, 256, 256):
            raise ValueError("Unexpected native or RGB teacher shape")
        if len(item["samples"]) != 2 * len(boot.ANCHORS) or len(item["lengths"]) != len(
            item["samples"]
        ):
            raise ValueError("Incomplete sparse teacher")
        for s, c, _, clean, raw in item["samples"]:
            if s != seed or c not in allowed:
                raise ValueError("Wrong teacher budget")
            if clean.shape != native_shape or raw.shape != (3, 256, 256):
                raise ValueError("Unexpected native or RGB observation shape")
            if c not in pair["budgets"]:
                if c not in item["failed_caps"]:
                    raise ValueError("Missing budget without failure record")
                # The capped component reduces to the uncompressed teacher loss.
                pair["budgets"][c] = pair["full_rgb"]
        pairs[seed] = pair
        samples.extend(item["samples"])
        lengths.extend(item["lengths"])
    sizes = torch.tensor(lengths, dtype=torch.float32, device=run.DEVICE)
    if sizes.shape != (len(samples), 3) or not (sizes > 0).all():
        raise ValueError("Invalid teacher byte measurements")
    return pairs, samples, sizes


@torch.no_grad()
def router_prior(views, metric):
    # Each grid has one finite-difference estimate. The two anchor budgets here
    # are only probe points for the initial affine slope, not routing classes.
    policy = views[100].policy
    coeff = policy.router.prior.coefficients
    total = torch.zeros_like(coeff)
    for n in shard(GRIDS):
        seeds = [s for s in TEACHERS if horizon(s) == n][:3]
        pairs = {s: read(f"teachers/{s}", mmap=True)["pair"] for s in seeds}
        boot._fit_router(views[n].native, policy, pairs, metric)
        total.add_(coeff)
        print("Prior grid", run.rank, n, flush=True)
    if run.world > 1:
        dist.all_reduce(total)
    coeff.copy_(total / len(GRIDS))


def optimize(module, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    sync_grads(module)
    torch.nn.utils.clip_grad_norm_(module.parameters(), 1, error_if_nonfinite=True)
    opt.step()


def fit_prior(prior, pairs, samples, lengths, metric, steps=900):
    prior.requires_grad_(True)
    for module in (prior.rate, prior.native_adapter, prior.head):
        module.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in prior.parameters() if p.requires_grad], lr=0.0015, weight_decay=1e-4
    )
    for ids, _, caps, p, _, raw, full, capped in boot._batches(
        pairs, samples, steps, run.DEVICE, STAGE + run.rank
    ):
        x = boot._rgb(raw, run.DEVICE)
        out, base = prior(x, p, caps / 8192)
        lp = 0.65 * metric(out, full).mean() + 0.35 * metric(out, capped).mean()
        structure = F.l1_loss(F.avg_pool2d(out, 4), F.avg_pool2d(full, 4)) + 0.4 * F.l1_loss(
            out, capped
        )
        change = prior.rate(boot._rate_features(out, True)).flatten() - base
        excess = F.relu((lengths[ids, 1] / caps).log() + change)
        budget = 1.5 * torch.tanh(excess / 1.5).mean()
        optimize(
            prior,
            opt,
            1.1 * lp + 1.4 * structure + 0.3 * boot._edges(out, full, capped) + 0.48 * budget,
        )
    prior.requires_grad_(False)
    prior.zero_grad(set_to_none=True)


def distill(adapter, net, pairs, samples, steps=1920, *, backbone=None):
    if run.LATENT != hasattr(backbone, "decode"):
        raise ValueError("Distillation requires the matching pixel or latent backbone")

    def embed(x):
        return net((x + 1) * 0.5)[0].flatten(1)

    with torch.no_grad():
        goals = torch.stack([p["full_native"] for p in pairs.values()]).float().to(run.DEVICE)
        sums = torch.stack([goals.sum((0, 2, 3)), goals.square().sum((0, 2, 3))])
        # Count native spatial sites across ranks, including uneven teacher shards.
        count = torch.tensor(goals.numel() // goals.shape[1], device=run.DEVICE)
        if run.world > 1:
            dist.all_reduce(sums)
            dist.all_reduce(count)
        mu, second = (sums / count).unbind()
        adapter.center.copy_(mu[None, :, None, None])
        adapter.scale.copy_((second - mu.square()).clamp_min(0.01).sqrt()[None, :, None, None])
        targets = {}
        ids = list(pairs)
        for i in range(0, len(ids), 8):
            keys = ids[i : i + 8]
            targets.update(
                zip(keys, embed(boot._rgb([pairs[s]["full_rgb"] for s in keys], run.DEVICE)))
            )
    adapter.requires_grad_(True)
    for m in (adapter.delivery, adapter.jump_scale, adapter.hop_conditioner):
        m.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad], lr=0.00055, weight_decay=1e-4
    )
    for j, batch in enumerate(
        boot._batches(pairs, samples, steps, run.DEVICE, STAGE + 10 + run.rank)
    ):
        _, seeds, caps, progress, clean, _, full, capped = batch
        x = torch.stack(clean).to(full)
        goal = torch.stack([pairs[s]["full_native"] for s in seeds]).to(full)
        pred = adapter.predict(x, progress, caps)
        # The decoder receives the unbounded latent and propagates the RGB loss.
        out = adapter.output(boot._decode(backbone, pred), progress, caps)
        delta = (pred - goal) / adapter.scale
        native = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.15)
        rgb = 0.7 * F.l1_loss(out, full) + 0.3 * F.l1_loss(out, capped)
        texture = F.l1_loss(
            boot.detail_norm(out), 0.65 * boot.detail_norm(full) + 0.35 * boot.detail_norm(capped)
        )
        excess = (
            adapter.delivery.rate(boot._rate_features(out, True)).flatten() - (caps / 8192).log()
        )
        loss = (
            0.65 * native
            + rgb
            + 0.65 * boot._edges(out, full, capped)
            + 1.2 * texture
            + 0.22 * F.softplus(6 * excess).mean() / 6
        )
        if j % 3 == 0:
            target = torch.stack([targets[s] for s in seeds])
            loss = loss + 1.75 * (1 - F.cosine_similarity(embed(out), target).mean())
        optimize(adapter, opt, loss)
        if run.rank == 0 and (j + 1) % 128 == 0:
            print("distillation", j + 1, "of", steps, "loss", float(loss.detach()), flush=True)
    adapter.requires_grad_(False)


def warm():
    if present("warm"):
        return
    views = engines()
    policy = views[100].policy.train()
    native_shape = views[100].native.initial(STAGE).shape[1:]
    net, metric = networks()
    if run.rank == 0 and not present("rates"):
        _, samples, lengths = examples(TEACHERS, native_shape)
        boot._fit_rates(policy, samples, lengths, 1920)
        save("rates", dict(policy=policy.state_dict()))
        del samples, lengths, _
    barrier()
    policy.load_state_dict(read("rates")["policy"], strict=True)
    router_prior(views, metric)
    pairs, samples, lengths = examples(shard(TEACHERS), native_shape)
    fit_prior(policy.adapter.delivery, pairs, samples, lengths, metric)
    distill(policy.adapter, net, pairs, samples, backbone=views[100].native)
    if run.rank == 0:
        save("warm", dict(policy=policy.state_dict()))
    barrier()
