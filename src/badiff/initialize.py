# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Optimization stages and frozen-path readouts for shared model initialization."""

from dataclasses import dataclass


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


def _log_bytes(policy, image):
    """Use the frozen RGB rate regressor as a differentiable length estimate."""
    rate = policy.rate
    features = (rate.features(image.float()) - rate.center) / rate.scale.clamp_min(1e-6)
    return rate.regressor(features).flatten().mean()


def _head_output(engine, row, cap):
    entry = row[cap]
    clean = entry["clean"].to(engine.native.device)
    return engine._readout(clean, entry["frame"]["pos"], cap)[0]
