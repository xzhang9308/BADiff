# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Calibrate one balanced stop rule from all five budgets."""

import numpy as np
import torch
from torch.nn import functional as F

from .codec import encode
from .common import CAPS, EARLIEST

PRICES = np.interp(CAPS, (10240, 15360), (0.0015, 0.0009))
N_FEATURES = 38
MARGIN = 0.0005
L2 = 0.003


@torch.no_grad()
def observe(engine, seed, net, metric):
    """Compare each possible stop to the full teacher with the same seed."""
    target = engine.teacher(seed)
    ref = net((target + 1) / 2)[0].flatten(1)
    traces = []
    for cap in CAPS:
        visits = []
        for visit in engine.exit_trace(seed, cap):
            (raw,) = visit["images"]
            delivery = encode(raw, cap)
            decoded = delivery.decoded
            feature = net((decoded + 1) / 2)[0].flatten(1)
            visits.append(
                dict(
                    pos=visit["pos"],
                    calls=visit["calls"],
                    control=visit["control"].flatten().tolist(),
                    encodes=delivery.attempts,
                    size=len(delivery.packet),
                    lpips=float(metric(decoded, target).mean()),
                    semantic=float(1 - F.cosine_similarity(feature, ref).mean()),
                )
            )
        if not visits or visits[-1]["pos"] != engine.horizon:
            raise ValueError("Incomplete calibration trajectory")
        traces.append((visits, cap))
    return traces


def cost(v, cap, price):
    return (
        v["lpips"]
        + 0.4 * v["semantic"]
        + 0.003 * v["size"] / cap
        + 0.002 * (v["encodes"] - 1)
        + price * v["calls"]
    )


def labels(visits, cap, price, *, horizon=100):
    """Label the current visit sufficient if no later visit materially improves its cost."""
    best = float("inf")
    rows = []
    for v in reversed(visits):
        if 100 * v["pos"] < EARLIEST * horizon:
            continue
        value = cost(v, cap, price)
        sufficient = value <= best + MARGIN
        if v["pos"] < horizon:  # terminal is compulsory in both train replay and deployment
            rows.append((v["control"], int(sufficient)))
        best = min(best, value)
    return rows


def fit_rule(traces, prices, *, horizon=100):
    from scipy.optimize import minimize
    from scipy.special import expit

    xs, targets, weights = [], [], []
    for trace, cap in traces:
        values = labels(trace, cap, prices[CAPS.index(cap)], horizon=horizon)
        for x, y in values:
            xs.append(x)
            targets.append(y)
            weights.append(1 / len(values))
    x, y, w = np.array(xs, dtype=float), np.array(targets, dtype=float), np.array(weights, dtype=float)
    if not (len(y) and y.min() == 0 and y.max() == 1 and x.shape == (len(y), N_FEATURES)):
        raise ValueError("Degenerate teacher set")
    w /= w.sum()
    center = w @ x
    scale = np.sqrt(w @ (x - center) ** 2).clip(min=1e-5)
    z = np.clip((x - center) / scale, -6, 6)
    design = np.column_stack((z, np.ones(len(y))))

    def objective(coef):
        logits = design @ coef
        loss = w @ (np.logaddexp(0.0, logits) - y * logits) + 0.5 * L2 * (coef[:-1] @ coef[:-1])
        grad = design.T @ (w * (expit(logits) - y))
        grad[:-1] += L2 * coef[:-1]
        return loss, grad

    solution = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=500, ftol=1e-11, gtol=1e-8),
    )
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(str(solution.message))
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        coefficient=solution.x[:-1].tolist(),
        offset=float(solution.x[-1]),
        positive=float(w @ y),
        count=len(y),
    )


def decision(weights, horizon, device="cuda"):
    center, scale, coefficient = [
        torch.as_tensor(weights[k], dtype=torch.float32, device=device)
        for k in ("center", "scale", "coefficient")
    ]
    if not (center.shape == scale.shape == coefficient.shape == (N_FEATURES,)) or not (scale > 0).all():
        raise ValueError("Invalid stopping model")

    def decide(control, pos, calls):
        if pos * 100 < EARLIEST * horizon:
            return False
        score = (((control - center) / scale).clamp(-6, 6) * coefficient).sum() + weights["offset"]
        return bool(score >= 0)

    return decide
