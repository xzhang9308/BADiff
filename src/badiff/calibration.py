# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""One grid-conditioned early exit rule across all sampling grids and byte budgets."""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from . import shared as run
from .common import EARLIEST
from .parallel_codec import cpu_input, encode_cpu, on_device, workers

# The pooled observation and its nine interactions are shared by RGB, VQ and KL
# policies. The last three values specify the current sampling grid.
WIDTH = 29 + 9 + 3
MARGIN = 0.0005
L2 = 0.003
CALL_COST = 0.20


def _cost(packet, cap, calls, horizon, target, reference, net, metric):
    if packet.decoded is None:
        # Infeasible actions cannot beat any delivered candidate. A failed
        # encode is not an image and has neither a semantic nor a pixel loss.
        return math.inf
    if not 0 < len(packet.packet) <= cap:
        raise ValueError("Invalid calibration delivery")
    embedding = net((packet.decoded + 1) / 2)[0].flatten(1)
    distance = metric(packet.decoded, target).mean()
    semantic = 1 - F.cosine_similarity(embedding, reference).mean()
    value = (
        float(distance + 0.4 * semantic)
        + 0.003 * len(packet.packet) / cap
        + 0.002 * (packet.attempts - 1)
        + CALL_COST * calls / horizon
    )
    if not math.isfinite(value):
        raise ValueError("Non-finite calibration cost")
    return value


def _labels(costs):
    # Last visit is compulsory. If every remaining delivery fails, an
    # earlier failed action must still be labelled 'continue' (inf <= inf).
    best = costs[-1]
    labels = []
    for value in reversed(costs[:-1]):
        labels.append(math.isfinite(value) and value <= best + MARGIN)
        best = min(best, value)
    return labels[::-1]


@contextmanager
def _workers():
    count = workers()
    # Match the parent thread limits without changing the global settings.
    with ThreadPoolExecutor(
        max_workers=count, initializer=torch.init_num_threads, thread_name_prefix="cal-jxl"
    ) as pool:
        yield pool, 2 * count


@torch.no_grad()
def _observe(engine, seed, caps, net, metric, pool, limit):
    caps = tuple(caps)
    n = engine.horizon
    target = engine.teacher(seed)
    reference = net((target + 1) / 2)[0].flatten(1)
    pending = deque()
    xs, traces = [], []

    def drain():
        future, costs, cap, calls = pending.popleft()
        packet = on_device(future.result(), target.device)
        value = _cost(packet, cap, calls, n, target, reference, net, metric)
        costs.append(value)

    for cap in caps:
        pos = calls = 0
        costs = []
        traces.append(costs)
        for visit in engine.exit_trace(seed, cap):
            if not (
                pos < visit["pos"] <= n
                and calls < visit["calls"] <= visit["pos"]
                and 100 * visit["pos"] >= EARLIEST * n
            ):
                raise ValueError("Invalid calibration trajectory")
            pos, calls = visit["pos"], visit["calls"]
            (raw,) = visit["images"]
            cpu = cpu_input(raw)
            pending.append((pool.submit(encode_cpu, cpu, cap, required=False), costs, cap, calls))
            if pos < n:
                xs.append(visit["control"].flatten().float().to("cpu", copy=True))
            if len(pending) >= limit:
                drain()
        if pos != n:
            raise ValueError("Incomplete calibration trajectory")
    while pending:
        drain()
    if any(len(costs) < 2 for costs in traces):
        raise ValueError("Incomplete calibration trajectory")
    ys = [label for costs in traces for label in _labels(costs)]
    x = torch.stack(xs)
    if x.shape != (len(ys), WIDTH) or not torch.isfinite(x).all():
        raise ValueError("Invalid calibration features")
    return dict(
        seed=seed,
        steps=n,
        caps=caps,
        lengths=[len(costs) - 1 for costs in traces],
        failures=[costs.count(math.inf) for costs in traces],
        x=x,
        y=torch.tensor(ys, dtype=torch.bool),
    )


def _phase(final):
    from .shared import CAL, RECAL

    return ("recal", RECAL, "joint", "final_stop") if final else ("cal", CAL, "initial", "stop")


def capture(final=False):
    from .shared import budgets, engines, horizon, networks, present, read, save, shard

    group, seeds, source, output = _phase(final)
    if present(output):
        return
    views = engines(read(source))
    net, metric = networks()
    with _workers() as (pool, limit):
        for seed in shard(seeds):
            key = f"{group}/{seed}"
            if present(key):
                continue
            n = horizon(seed)
            row = _observe(views[n], seed, budgets(seed), net, metric, pool, limit)
            save(key, row)
            print(group, run.rank, n, seed, "failed exits", sum(row["failures"]), flush=True)


def fit_rule(records):
    """Fit on the CPU in bounded blocks. Each trajectory gets equal mass."""
    from scipy.optimize import minimize
    from scipy.special import expit

    blocks, pending = [], []
    total = positive = failures = visits = count = positives = 0
    center = np.zeros(WIDTH)
    for row in records:
        xs, ys = row["x"].numpy(), row["y"].numpy()
        lengths = np.asarray(row["lengths"], dtype=int)
        if (
            np.any(lengths <= 0)
            or lengths.sum() != len(ys)
            or xs.shape != (len(ys), WIDTH)
            or len(lengths) != len(row["caps"])
            or len(row["failures"]) != len(lengths)
        ):
            raise ValueError("Inconsistent calibration record")
        ws = np.repeat(1.0 / lengths, lengths)
        center += ws @ xs
        total += len(lengths)
        positive += ws @ ys
        positives += int(ys.sum())
        failures += sum(row["failures"])
        visits += len(ys) + len(lengths)
        count += len(ys)
        pending.append((xs, ys, ws))
        # Compact small per-seed tensors into contiguous numerical blocks.
        if len(pending) == 64:
            blocks.append(_pack(pending))
            pending.clear()
    if pending:
        blocks.append(_pack(pending))
    if not 0 < positives < count or not np.isfinite(center).all():
        raise ValueError("Degenerate calibration labels or features")
    center /= total
    variance = np.zeros(WIDTH)
    for x, _, w in blocks:
        w /= total
        x -= center
        variance += w @ np.square(x)
    scale = np.sqrt(variance).clip(min=1e-5)
    for x, _, _ in blocks:
        x /= scale
        np.clip(x, -6, 6, out=x)

    def objective(theta):
        coef, bias = theta[:-1], theta[-1]
        loss = 0.5 * L2 * (coef @ coef)
        grad = np.zeros_like(theta)
        grad[:-1] = L2 * coef
        for x, y, w in blocks:
            logits = x @ coef + bias
            loss += w @ (np.logaddexp(0.0, logits) - y * logits)
            residual = w * (expit(logits) - y)
            grad[:-1] += x.T @ residual
            grad[-1] += residual.sum()
        return loss, grad

    result = minimize(
        objective,
        np.zeros(WIDTH + 1),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=500, ftol=1e-11, gtol=1e-8),
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(str(result.message))
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        coefficient=result.x[:-1].tolist(),
        offset=float(result.x[-1]),
        positive=float(positive / total),
        count=count,
        trajectories=total,
        failed_exits=failures,
        candidate_exits=visits,
    )


def _pack(rows):
    return tuple(np.concatenate(columns, dtype=np.float64) for columns in zip(*rows))


def fit(final=False):
    from .shared import barrier, budgets, horizon, present, read, save

    group, seeds, _, output = _phase(final)

    def records():
        for seed in seeds:
            row = read(f"{group}/{seed}")
            if (row["seed"], row["steps"], row["caps"]) != (seed, horizon(seed), budgets(seed)):
                raise ValueError("Mismatched calibration record")
            yield row

    barrier()
    if run.rank == 0 and not present(output):
        weights = fit_rule(records())
        save(output, weights)
        print(
            output,
            weights["count"],
            "examples",
            weights["failed_exits"],
            "failed exits of",
            weights["candidate_exits"],
            flush=True,
        )
    barrier()


def decision(weights, horizon, device="cuda"):
    center, scale, coefficient = [
        torch.as_tensor(weights[k], dtype=torch.float32, device=device)
        for k in ("center", "scale", "coefficient")
    ]
    if (
        center.shape != (WIDTH,)
        or scale.shape != center.shape
        or coefficient.shape != center.shape
        or not (scale > 0).all()
        or not torch.isfinite(torch.stack([center, scale, coefficient])).all()
        or not math.isfinite(weights["offset"])
    ):
        raise ValueError("Invalid mixed-grid stopping model")

    def decide(control, pos, calls):
        if pos * 100 < EARLIEST * horizon:
            return False
        score = (((control.reshape(WIDTH) - center) / scale).clamp(-6, 6) * coefficient).sum()
        return bool(score + weights["offset"] >= 0)

    return decide
