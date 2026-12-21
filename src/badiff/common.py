# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Shared sampling geometry, stop features and rate-conditioned residuals."""

import hashlib
import math
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import RATES
from .seeds import STAGE_SEEDS

SEED = 309014
STEPS = (100, 200, 500)
CAPS = tuple(int(rate * 256 * 256 / 8) for rate in RATES)
HOPS = (1, 2, 4, 8)
EARLIEST = 68
WINDOW = 5


def stage_seed(dataset, model, steps, stage):
    """Return the fixed seed for a supported recipe and stage."""
    if type(steps) is not int:
        raise ValueError("Expected an integer step count")
    try:
        return STAGE_SEEDS[dataset, model][stage][steps]
    except (KeyError, TypeError):
        raise ValueError(
            f"No seed for {dataset!r}, {model!r}, {steps} steps, stage {stage!r}"
        ) from None


def timesteps(steps, latent):
    """The underlying 1,000 diffusion times use leading VQ or trailing pixel spacing."""
    if type(steps) is not int or steps not in STEPS:
        raise ValueError(f"Expected a step count in {STEPS}")
    stride = 1000 // steps
    return tuple(range(1000 - stride if latent else 999, -1, -stride))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as reader:
        while chunk := reader.read(1 << 20):
            value.update(chunk)
    return value.hexdigest()


def sampling_profile(seed):
    """Alternate calibration histories in a fixed four-way seed order."""
    return ("constant", "ramp")[(seed // 4 + seed % 4) % 2]


def history_scale(profile, progress):
    if profile == "constant":
        return 1.0
    if profile == "ramp":
        return min(1.0, max(0.25, 0.25 + 2.5 * (progress - 0.1)))
    raise ValueError(f"Unknown history profile: {profile!r}")


def valid_hops(index, horizon):
    return tuple(h for h in HOPS if index + h < horizon)


@dataclass(frozen=True)
class _Grid:
    native: object
    times: tuple
    spans: dict
    response: dict


def prepare(native):
    """Precompute scalar coefficients once per configured native grid, outside timing."""

    if hasattr(native, "flow_grid"):
        return native.flow_grid
    times = tuple(native.times)
    alpha = native.alpha.detach().cpu().tolist()
    if (
        len(times) != native.horizon
        or len(times) < 2
        or not 0 <= times[-1] < times[0] < len(alpha)
        or any(i <= j for i, j in pairwise(times))
    ):
        raise ValueError("Expected a descending DDIM grid")
    values = [alpha[t] for t in times]
    if any(not 0 < a < b < 1 for a, b in pairwise(values)):
        raise ValueError("Expected increasing cumulative alpha along the DDIM grid")
    log_snr_half = [0.5 * math.log(a / (1 - a)) for a in values]
    spans, response = {}, {}
    for i, a in enumerate(values):
        for hop in HOPS:
            j = i + hop
            if j >= native.horizon:
                continue
            b = values[j]
            spans[i, hop] = log_snr_half[j] - log_snr_half[i]
            response[i, hop] = math.sqrt(b) - math.sqrt((1 - b) * a / (1 - a))
    return _Grid(native, times, spans, response)


def features(inputs, logit):
    """Frozen rate statistics, trajectory state and smooth budget/time interactions."""
    if inputs.shape[1] == 37:
        # Keep the 38-value calibration interface. Only pool channel statistics
        # here, after the four-channel controller has computed its own logits.
        stats = F.adaptive_avg_pool1d(inputs[:, :32].reshape(-1, 8, 4), 3)
        inputs = torch.cat((stats.flatten(1), inputs[:, -5:]), 1)
    p, _, budget, gap, motion = inputs[:, -5:].unbind(1)
    log_motion = motion.clamp_min(0.00001).log()
    extra = torch.stack(
        (
            logit.flatten(),
            log_motion,
            p * p,
            p * budget,
            gap * budget,
            gap * p,
            p * log_motion,
            budget * log_motion,
            gap.square(),
        ),
        1,
    )
    return torch.cat((inputs, extra), 1)


def window(visited, horizon):
    """Retain the true predecessor even when the first replayed jump skips visits."""
    if (
        not visited
        or visited[0][0] != 0
        or visited[-1][0] >= horizon
        or any(b[0] - a[0] not in HOPS for a, b in pairwise(visited))
    ):
        raise ValueError("Invalid route")
    active = [k for k, (i, _, _) in enumerate(visited) if (i + 1) / horizon >= 0.35]
    if not active:
        raise ValueError("No FiLM visits before STOP")
    first = active[-WINDOW:][0]
    previous, _, prediction = visited[first - 1]
    mid = min(active, key=lambda k: abs(visited[k][0] + 1 - 0.60 * horizon))
    index, state, _ = visited[mid]
    return dict(
        indices=[item[0] for item in visited[first:]],
        calls=len(visited),
        pos=visited[-1][0] + 1,
        modulated=len(active),
        horizon=horizon,
        state=visited[first][1].detach().to("cpu", copy=True),
        previous_index=previous,
        previous_clean=prediction.detach().float().to("cpu", copy=True),
        mid_index=index,
        mid_state=state.detach().to("cpu", copy=True),
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, 12, 1)
        self.spatial = nn.Conv2d(12, 12, 3, padding=1, groups=12)
        self.film = nn.Linear(2, 24)
        self.expand = nn.Conv2d(12, channels, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x, cap, progress):
        condition = x.new_tensor([(cap - 12800) / 2560, progress])
        gain, bias = self.film(condition).chunk(2)
        hidden = self.spatial(self.reduce(x))
        adjusted = hidden * (1 + gain[:, None, None]) + bias[:, None, None]
        return x + self.expand(F.silu(adjusted))


class Sampler:
    """Share the online rule and differentiable tail replay across both backbones."""

    def __init__(self, native, policy, model):
        policy.check_grid(native)
        self.native = native
        self.horizon = native.horizon
        self.grid = prepare(native)
        self.policy = policy
        self.model = model

    def _corrected(self, clean, progress, cap):
        return self.policy.adapter.predict(clean, progress, cap)

    @torch.no_grad()
    def _walk(self, seed, cap, decide, capture, trace):
        if type(cap) is not int or cap not in CAPS:
            raise ValueError("Unexpected byte budget")
        profile = sampling_profile(seed) if trace else "constant"
        state = self.native.initial(seed)
        index = calls = 0
        history = thumbnail = None
        visited = []
        best_mid = None
        while True:
            pos = index + 1
            progress = pos / self.horizon
            if progress >= 0.35:
                eps, clean = self.model.predict(self.native, state, index, seed, cap, progress)
            else:
                eps, clean = self.model.raw_step(self.native, state, index, seed)
            calls += 1
            if capture:
                visited.append((index, state, clean))
                # Keep the five-step replay window, its predecessor, and the
                # closest active state to 60%. Older visits only need indices.
                if progress >= 0.35 and (
                    best_mid is None
                    or abs(pos - 0.60 * self.horizon)
                    < abs(visited[best_mid][0] + 1 - 0.60 * self.horizon)
                ):
                    best_mid = len(visited) - 1
                old = len(visited) - WINDOW - 2
                if old >= 0 and old != best_mid:
                    visited[old] = (visited[old][0], None, None)
            step = self.policy.step(clean, progress, cap, thumbnail, calls)
            if 100 * pos >= EARLIEST * self.horizon:
                control = step["control"]
                if trace:
                    # Stream decoded candidates to calibration instead of holding
                    # up to 161 full-resolution images on a 500-step grid.
                    yield dict(
                        pos=pos, calls=calls, control=control, images=self._readout(clean, pos, cap)
                    )
                    if pos == self.horizon:
                        return
                elif pos == self.horizon or decide(control, pos, calls):
                    frame = window(visited, self.horizon) if capture else None
                    yield self._readout(clean, pos, cap), dict(calls=calls, pos=pos), frame
                    return
            choices = valid_hops(index, self.horizon)
            hop = choices[int(step["route_logits"][0, : len(choices)].argmax())]
            state = self._advance(eps, clean, step["corrected"], index, hop, cap, history, profile)
            thumbnail, history = step["thumbnail"], (index, clean.detach().float())
            index += hop

    def exit_trace(self, seed, cap):
        return self._walk(seed, cap, None, False, True)

    def generate(self, seed, cap, decide, *, capture=False):
        return next(self._walk(seed, cap, decide, capture, False))

    def mid_loss(self, frame, seed, cap, target):
        index = frame["mid_index"]
        state = frame["mid_state"].to(self.native.alpha.device)
        _, clean = self.model.predict(
            self.native, state, index, seed, cap, (index + 1) / self.horizon
        )
        if clean.shape != target.shape:
            raise ValueError("Teacher and prediction shapes differ")
        return F.smooth_l1_loss(clean.float(), target.to(clean.device).float())

    def replay(self, frame, seed, cap):
        """Differentiate through the captured tail with its original predecessor."""
        indices = frame["indices"]
        prior = frame["previous_index"]
        if (
            frame["horizon"] != self.horizon
            or not 1 <= len(indices) <= WINDOW
            or (indices[0] + 1) / self.horizon < 0.35
            or prior < 0
            or indices[0] - prior not in HOPS
            or indices[-1] + 1 != frame["pos"]
            or not EARLIEST * self.horizon <= 100 * frame["pos"] <= 100 * self.horizon
            or any(b - a not in HOPS for a, b in pairwise(indices))
        ):
            raise ValueError("Invalid training tail")
        history = prior, frame["previous_clean"].to(self.native.alpha.device)
        state = frame["state"].to(self.native.alpha.device)
        for k, index in enumerate(indices):
            progress = (index + 1) / self.horizon
            args = self.native, state, index, seed, cap, progress
            if torch.is_grad_enabled():
                eps, clean = checkpoint(self.model.predict, *args, use_reentrant=False)
            else:
                eps, clean = self.model.predict(*args)
            if k + 1 == len(indices):
                return self._readout(clean, frame["pos"], cap)
            corrected = self._corrected(clean, progress, cap)
            hop = indices[k + 1] - index
            state = self._advance(eps, clean, corrected, index, hop, cap, history, "constant")
            history = index, clean.detach().float()
