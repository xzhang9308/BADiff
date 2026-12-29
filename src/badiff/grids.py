# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Bind one BADiff parameter set to multiple sampling horizons."""

import math
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import torch

from . import ddim, flow, ldm
from .assets import PUBLIC
from .common import GRIDS, HOPS, STAGE, TEST, prepare, timesteps
from .router import Joint, TrajectoryModel


def grid_times(family, n):
    """DiT uses the leading indices as labels and integrates on its own linear path."""
    if family not in ("ddim", "ldm", "dit"):
        raise ValueError("Expected a DDIM, LDM or DiT backbone")
    return timesteps(n, latent=family != "ddim")


class GridScheduler:
    """Deterministic DDIM with the actual successor alpha for fractional strides."""

    def __init__(self, original, times, alpha, *, clip):
        self.timesteps = times
        self.init_noise_sigma = original.init_noise_sigma
        self.alpha = alpha
        self.final_alpha_cumprod = original.final_alpha_cumprod.to(alpha)
        self.next_time = dict(zip(times, (*times[1:], None), strict=True))
        self.clip = clip

    def step(self, eps, t, state, eta=0.0):
        if eta != 0:
            raise ValueError("Only deterministic sampling is supported")
        nxt = self.next_time[t]
        a = self.alpha[t]
        b = self.final_alpha_cumprod if nxt is None else self.alpha[nxt]
        clean = (state - (1 - a).sqrt() * eps) / a.sqrt()
        if self.clip:
            clean = clean.clamp(-1, 1)
        return SimpleNamespace(
            pred_original_sample=clean, prev_sample=b.sqrt() * clean + (1 - b).sqrt() * eps
        )


def geometry(native):
    """Represent the horizon, noise level and local distances between sampling times."""
    grid = prepare(native)
    if hasattr(native, "flow_grid"):
        snr = grid.half_log_snr
    else:
        alpha = native.alpha[list(native.times)].detach().cpu().double()
        snr = torch.logit(alpha) / 2
    info, spans = [], []
    for i in range(native.horizon):
        gap = grid.spans[min(i, native.horizon - 2), 1]
        info.append(
            [math.log2(native.horizon / 200), float(snr[i]) / 5, math.log(gap / 0.04) / 4]
        )
        spans.append([math.log(grid.spans.get((i, h), 0.04) / 0.04) / 4 for h in HOPS])
    return torch.tensor(info, device=native.device), torch.tensor(spans, device=native.device)


def _view(source, family, n):
    native = copy(source)
    native.times, native.horizon = grid_times(family, n), n
    if family == "dit":
        flow.set_grid(native)
    else:
        native.scheduler = GridScheduler(
            source.scheduler, native.times, native.alpha, clip=family == "ddim"
        )
        if family == "ldm":
            native.transitions = ldm.transitions(native.alpha, native.times)
    native.grid_info, native.spans = geometry(native)
    return native


def _joint(family, native):
    if family == "ddim":
        return Joint(native, ddim.PixelPyramid(), ddim.raw_step)
    if hasattr(native, "joint"):
        return native.joint(ldm.raw_step)
    return Joint(native, ldm.VQHead(), ldm.raw_step)


def engines(family, backbone, device, state=None, grids=GRIDS, *, testing=False):
    """Load the frozen backbone once. Only schedule-dependent buffers vary by grid."""
    backbone, device, grids = Path(backbone), torch.device(device), tuple(grids)
    allowed = TEST if testing else GRIDS
    if (
        not grids
        or len(set(grids)) != len(grids)
        or any(type(n) is not int or n not in allowed for n in grids)
    ):
        raise ValueError(f"Expected distinct sampling horizons from {allowed}")
    dataset, _, model = backbone.name.rpartition("-")
    if model != family or (dataset, family) not in PUBLIC:
        raise ValueError("Backbone directory and model do not match")
    if state is not None and (
        state.get("family", family) != family or state.get("dataset", dataset) != dataset
    ):
        raise ValueError("Unexpected checkpoint model or dataset")
    result = {}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(STAGE)
        if family == "ddim":
            source = ddim.PixelBackbone(backbone, 100, device)
            controller, sampler = TrajectoryModel, ddim.DDIM
        else:
            source = ldm.native_for(backbone, 100, device)
            controller, sampler = ldm.policy_for(backbone), ldm.LDM
        first = None
        for n in grids:
            native = _view(source, family, n)
            policy = controller(native, first).to(device).eval().requires_grad_(False)
            if first is None:
                first = policy
                model = _joint(family, native).to(device).eval()
                if state is not None:
                    policy.load_state_dict(state["policy"], strict=True)
                    if "model" in state:
                        model.load_state_dict(state["model"], strict=True)
            result[n] = sampler(native, policy, model)
    return result
