# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Train the controller's initial priors and adapter from one frozen backbone.

All targets come from the selected backbone, its own seeds and actual JPEG XL
packets. The dense endpoints are reused by subsequent on-policy training.
"""

import json
import math
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from .codec import _run, encode, png
from .common import digest
from .probe import codec_sample
from .router import SIZE, _rate_features

CAPS = (10240, 15360)
ANCHORS = (0.30, 0.45, 0.55, 0.65, 0.73, 0.80, 0.86, 0.91, 0.96, 1.0)


def _decode(native, clean):
    return native.decode(clean) if hasattr(native, "decode") else clean.clamp(-1, 1)


def _bytes(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte()[0].cpu()


def _rgb(images, device):
    return torch.stack(images).to(device=device, dtype=torch.float32) / 127.5 - 1


def _stride(progress, cap):
    if progress < 0.12 or progress >= 0.85:
        return 1
    return 3 if cap == CAPS[0] and 0.30 <= progress < 0.70 else 2


@torch.no_grad()
def _trajectory(native, seed, cap=None, route=None):
    """Dense teacher, sparse observations or a fixed-call routing probe."""
    state = native.initial(seed)
    horizon = native.horizon
    captures = []
    index = calls = 0
    while True:
        if hasattr(native, "epsilon"):
            t = native.times[index]
            eps = native.epsilon(state, t)
            step = native.scheduler.step(eps, t, state, eta=0.0)
            clean = step.prev_sample if index == horizon - 1 else step.pred_original_sample
        else:
            eps, step = native.step(state, index)
            clean = step.pred_original_sample
        calls += 1
        position = index + 1
        if cap is not None and position >= round(ANCHORS[len(captures)] * horizon):
            captures.append((position / horizon, clean[0].to("cpu", torch.float16)))
        if position == horizon:
            return clean, captures
        if route is not None:
            # Warp the native grid while reserving a distinct step for every call.
            warp, detail = route
            contrast = clean.std((2, 3)).mean().item()
            coefficient = min(0.95, max(-0.95, warp + detail * math.tanh(4 * (contrast - 0.5))))
            p = calls / (horizon // 2 - 1)
            target = round((horizon - 1) * (p + coefficient * p * (1 - p)))
            nxt = max(index + 1, min(horizon - horizon // 2 + calls, target))
        else:
            stride = 1 if cap is None else _stride(position / horizon, cap)
            nxt = min(index + stride, horizon - 1)
        if nxt == index + 1:
            state = step.prev_sample
        elif hasattr(native, "flow_grid"):
            state = clean + (1 - nxt / horizon) * eps
        else:
            b = native.alpha[native.times[nxt]]
            state = b.sqrt() * clean.float() + (1 - b).sqrt() * eps.float()
        index = nxt


@torch.no_grad()
def teacher(native, seed):
    """Return a full endpoint and two decoded budget teachers, all CHW on CPU."""
    clean, _ = _trajectory(native, seed)
    raw = _decode(native, clean)
    return dict(
        full_native=clean[0].to("cpu", torch.float16),
        full_rgb=_bytes(raw),
        budgets={cap: _bytes(encode(raw, cap).decoded) for cap in CAPS},
    )


def _fixed_bytes(pixels):
    with TemporaryDirectory() as tmp:
        source, packet = Path(tmp) / "raw.png", Path(tmp) / "raw.jxl"
        source.write_bytes(png(pixels))
        _run("cjxl", source, packet, "-d", "1", "-e", "5")
        return packet.stat().st_size


@torch.no_grad()
def _collect_seed(native, seed, device):
    """Measure fixed-distance bytes and visual bytes on the same clean estimates."""
    pair = teacher(native, seed)
    samples, lengths = [], []
    for cap in CAPS:
        _, captures = _trajectory(native, seed, cap)
        if len(captures) != len(ANCHORS) or captures[-1][0] != 1.0:
            raise ValueError("Incomplete sparse trajectory")
        for progress, clean in captures:
            raw = _bytes(_decode(native, clean[None].to(device, torch.float32)))
            pixels = raw.permute(1, 2, 0).numpy()
            rgb = _rgb([raw], device)
            smooth = F.avg_pool2d(F.pad(rgb, (2, 2, 2, 2), mode="replicate"), 5, 1)
            blurred = _bytes(smooth).permute(1, 2, 0).numpy()
            visual = codec_sample(None, pixels, seed, cap)[0]["visual_bytes"]
            reduced = codec_sample(None, blurred, seed, cap)[0]["visual_bytes"]
            lengths.append((_fixed_bytes(pixels), visual, reduced))
            samples.append((seed, cap, progress, clean, raw))
    return pair, samples, lengths


def _collect(native, seeds, device, stage, cache):
    """Resume verified seeds within this run and memory-map their sparse observations."""
    cache.mkdir(parents=True, exist_ok=True)
    teachers, samples, lengths = {}, [], []
    for seed in seeds:
        path = cache / f"{seed}.pt"
        record = path.with_suffix(".json")
        key = dict(stage=stage, seed=seed, steps=native.horizon, latent=hasattr(native, "epsilon"))
        if not record.exists():
            tmp = path.with_suffix(".partial")
            torch.save(_collect_seed(native, seed, device), tmp)
            tmp.replace(path)
            tmp.write_text(json.dumps(dict(**key, sha256=digest(path))))
            tmp.replace(record)
        if json.loads(record.read_text()) != dict(**key, sha256=digest(path)):
            raise ValueError(f"Wrong run or modified teacher shard at {path}")
        pair, rows, sizes = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        teachers[seed] = pair
        samples.extend(rows)
        lengths.extend(sizes)
        print(f"Verified controller teacher and JPEG XL probes for seed {seed}", flush=True)
    lengths = torch.tensor(lengths, dtype=torch.float32, device=device)
    if not (lengths > 0).all():
        raise ValueError("Empty training packet")
    return teachers, samples, lengths


def _step(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1, error_if_nonfinite=True)
    optimizer.step()


def _fit_rates(model, samples, lengths, updates):
    rate, visual = model.rate, model.adapter.delivery.rate
    rgb_stats, stats = [], []
    for i in range(0, len(samples), 8):
        rows = samples[i : i + 8]
        clean = torch.stack([r[3] for r in rows]).to(lengths)
        raw = _rgb([r[4] for r in rows], lengths.device)
        smooth = F.avg_pool2d(F.pad(raw, (2, 2, 2, 2), mode="replicate"), 5, 1)
        rgb_stats.append(rate.features(raw))
        stats.append(
            torch.stack(
                [
                    _rate_features(clean, False),
                    _rate_features(raw, True),
                    _rate_features(smooth, True),
                ],
                dim=1,
            )
        )
    x = torch.cat(rgb_stats)
    y = lengths[:, 0].log()
    rate.center.copy_(x.mean(0))
    rate.scale.copy_(x.std(0).clamp_min(0.001))
    x = (x - rate.center) / rate.scale
    rate.regressor[-1].bias.fill_(y.mean())
    stats = torch.cat(stats)
    target = (lengths[:, [1, 1, 2]] * (8 / SIZE**2)).log()
    rgb_opt = torch.optim.Adam(rate.regressor.requires_grad_(True).parameters(), lr=0.003)
    opt = torch.optim.AdamW(visual.requires_grad_(True).parameters(), lr=0.0015, weight_decay=1e-4)
    for _ in range(min(updates, 300)):
        rgb_opt.zero_grad(set_to_none=True)
        F.mse_loss(rate.regressor(x).flatten(), y).backward()
        rgb_opt.step()
        _step(opt, F.smooth_l1_loss(visual(stats).squeeze(-1), target, beta=0.2))
    if hasattr(rate, "native_regressor"):
        rate.native_regressor.load_state_dict(visual.state_dict())
    model.requires_grad_(False)


@torch.no_grad()
def _fit_router(native, model, teachers, metric):
    """Estimate shared and budget-dependent slopes on paired grid perturbations."""
    params = model.router.prior.coefficients
    params.zero_()
    rate = model.rate
    for axis in (1, -1):
        direction = params.new_tensor([1, axis])
        costs = []
        for sign in (-1, 1):
            trial = params[0] + 0.12 * sign * direction
            scores = []
            for cap_code, cap in zip((-1, 1), CAPS):
                route = (trial + cap_code * params[1]).tolist()
                risks = []
                for seed in list(teachers)[:3]:
                    clean, _ = _trajectory(native, seed, route=route)
                    x = _rgb([_bytes(_decode(native, clean))], params.device)
                    full = _rgb([teachers[seed]["full_rgb"]], params.device)
                    texture = (rate.features(x) - rate.center) / rate.scale
                    predicted = rate.regressor(texture).exp().mean()
                    lp = metric(x, full).mean()
                    structure = F.avg_pool2d(x - full, 4).abs().mean()
                    risks.append(
                        torch.maximum(lp / 0.065, structure / 0.03)
                        + 2 * F.relu(predicted / cap - 1)
                    )
                scores.append(torch.stack(risks).mean())
            costs.append(torch.stack(scores))
        low, high = (costs[1] - costs[0]) / 0.24
        gradient = torch.stack([(low + high) * direction, (high - low) * direction]) * 0.5
        if not torch.isfinite(gradient).all():
            raise ValueError("Nonfinite route risk")
        params.add_(gradient.clamp(-2, 2), alpha=-0.035).clamp_(-1, 1)


def detail_norm(x):
    high = x - F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return (F.avg_pool2d(high.square(), 8, 8) + 1e-5).sqrt()


def _edges(x, full, capped):
    def distance(y):
        return 0.5 * sum(F.l1_loss(x.diff(dim=d), y.diff(dim=d)) for d in (3, 2))

    return 0.65 * distance(full) + 0.35 * distance(capped)


def _batches(teachers, samples, updates, device, seed):
    for j in range(updates):
        cycle, offset = divmod(j * 2, len(samples))
        if offset == 0:
            order = np.random.default_rng([seed, cycle]).permutation(len(samples))
        indices = order[offset : offset + 2]
        seeds, caps, progress, clean, raw = zip(*(samples[i] for i in indices))
        full = _rgb([teachers[s]["full_rgb"] for s in seeds], device)
        capped = _rgb([teachers[s]["budgets"][c] for s, c in zip(seeds, caps)], device)
        yield indices, seeds, full.new_tensor(caps), full.new_tensor(
            progress
        ), clean, raw, full, capped


def _fit_prior(prior, teachers, samples, lengths, metric, updates, seed):
    # Only the RGB path of the observation prior participates in the controller.
    prior.requires_grad_(True)
    for module in (prior.rate, prior.native_adapter, prior.head):
        module.requires_grad_(False)
    params = [p for p in prior.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0015, weight_decay=1e-4)
    for ids, _, caps, p, _, raw, full, capped in _batches(
        teachers, samples, updates, lengths.device, seed
    ):
        x = _rgb(raw, lengths.device)
        out, base = prior(x, p, caps * (8 / SIZE**2))
        lp = 0.65 * metric(out, full).mean() + 0.35 * metric(out, capped).mean()
        structure = F.l1_loss(F.avg_pool2d(out, 4), F.avg_pool2d(full, 4)) + 0.4 * F.l1_loss(
            out, capped
        )
        change = prior.rate(_rate_features(out, True)).flatten() - base
        excess = F.relu((lengths[ids, 1] / caps).log() + change)
        budget = 1.5 * torch.tanh(excess / 1.5).mean()
        _step(opt, 1.1 * lp + 1.4 * structure + 0.3 * _edges(out, full, capped) + 0.48 * budget)
    prior.requires_grad_(False)


def _distill(native, adapter, net, teachers, samples, updates, device, seed):
    def embed(x):
        return net((x + 1) * 0.5)[0].flatten(1)

    targets = {}
    with torch.no_grad():
        seeds = list(teachers)
        goals = torch.stack([teachers[s]["full_native"] for s in seeds]).float()
        center = goals.mean((2, 3), keepdim=True).mean(0, keepdim=True)
        second = goals.square().mean((2, 3), keepdim=True).mean(0, keepdim=True)
        adapter.center.copy_(center)
        adapter.scale.copy_((second - center.square()).clamp_min(0.01).sqrt())
        for i in range(0, len(seeds), 8):
            keys = seeds[i : i + 8]
            targets.update(zip(keys, embed(_rgb([teachers[s]["full_rgb"] for s in keys], device))))

    adapter.requires_grad_(True)
    adapter.delivery.requires_grad_(False)
    adapter.hop_conditioner.requires_grad_(False)
    params = [p for p in adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00055, weight_decay=1e-4)
    for j, batch in enumerate(_batches(teachers, samples, updates, device, seed)):
        _, seeds, caps, progress, clean, _, full, capped = batch
        x = torch.stack(clean).to(full)
        goal = torch.stack([teachers[s]["full_native"] for s in seeds]).to(full)
        predicted = adapter.predict(x, progress, caps)
        out = adapter.output(_decode(native, predicted), progress, caps)
        delta = (predicted - goal) / adapter.scale
        native_loss = F.smooth_l1_loss(delta, torch.zeros_like(goal), beta=0.15)
        rgb = 0.7 * F.l1_loss(out, full) + 0.3 * F.l1_loss(out, capped)
        texture = F.l1_loss(detail_norm(out), 0.65 * detail_norm(full) + 0.35 * detail_norm(capped))
        log_bpp = adapter.delivery.rate(_rate_features(out, True)).flatten()
        excess = log_bpp - (caps * (8 / SIZE**2)).log()
        rate = F.softplus(6 * excess).mean() / 6
        loss = (
            0.65 * native_loss
            + rgb
            + 0.65 * _edges(out, full, capped)
            + 1.2 * texture
            + 0.22 * rate
        )
        if j % 3 == 0:
            target = torch.stack([targets[s] for s in seeds])
            loss = loss + 1.75 * (1 - F.cosine_similarity(embed(out), target, dim=1)).mean()
        _step(opt, loss)
        if (j + 1) % 128 == 0 or j + 1 == updates:
            print("distillation", j + 1, "/", updates, "loss", float(loss.detach()), flush=True)


def bootstrap(native, model, net, device, *, seeds, seed, updates=1920, metric=None, cache=None):
    """Fit an untrained controller in place. Return reusable dense and capped teachers."""
    seeds = tuple(int(value) for value in seeds)
    if not seeds or len(set(seeds)) != len(seeds) or updates < 1:
        raise ValueError("Expected distinct seeds and a positive update count")
    model.check_grid(native)
    torch.manual_seed(seed)
    if metric is None:
        import lpips

        metric = lpips.LPIPS(net="squeeze")
    metric.to(device).eval().requires_grad_(False)
    net.to(device).eval().requires_grad_(False)
    model.to(device).train().requires_grad_(False)
    with TemporaryDirectory() if cache is None else nullcontext(cache) as directory:
        teachers, samples, lengths = _collect(native, seeds, device, seed, Path(directory))
        _fit_rates(model, samples, lengths, updates)
        _fit_router(native, model, teachers, metric)
        _fit_prior(
            model.adapter.delivery, teachers, samples, lengths, metric, min(900, updates), seed
        )
        _distill(native, model.adapter, net, teachers, samples, updates, device, seed + 1)
        # Detach dense targets from the sparse file mappings before cleanup.
        teachers = {
            key: dict(
                full_rgb=pair["full_rgb"].clone(),
                full_native=pair["full_native"].clone(),
                budgets={c: pair["budgets"][c].clone() for c in CAPS},
            )
            for key, pair in teachers.items()
        }
        del samples
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    return teachers
