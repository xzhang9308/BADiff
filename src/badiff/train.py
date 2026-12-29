# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Checked records, training-set projection and the joint optimizer schedule."""

import json
import math

import torch

from .common import digest


def projector(real, dimensions):
    """Estimate the whitening transform solely from the training images."""
    if real.ndim != 2 or not 0 < dimensions < min(real.shape) or not torch.isfinite(real).all():
        raise ValueError("Invalid training population")
    center = real.mean(0)
    _, singular, vectors = torch.linalg.svd((real - center).double(), full_matrices=False)
    if singular[dimensions - 1] < 1.0e-8:
        raise ValueError("Degenerate training basis")
    projection = (
        vectors[:dimensions].T * (math.sqrt(len(real) - 1) / singular[:dimensions])
    ).float()
    return center, projection


def population_distance(query, bank, index):
    """Whitened Gaussian W2 in the train-only semantic subspace against N(0,I)."""
    n = len(bank)
    # Only the freshly decoded row carries a gradient. Multiplication by n
    # scales this single-row update to the full-population objective.
    data = torch.cat([bank[:index], query[None], bank[index + 1 :]]).double()
    mean = data.mean(0)
    residual = data - mean
    covariance = residual.T @ residual / (n - 1)
    ev = torch.linalg.eigvalsh(covariance)
    distance = (mean.square() + (ev.clamp_min(1e-8).sqrt() - 1).square()).mean()
    return distance, n * distance


def rates(index, length):
    if not 0 <= index < length or length < 2:
        raise ValueError("Invalid training step")
    factor = 0.25 + 0.375 * (1 + math.cos(math.pi * index / (length - 1)))
    return 0.00025 * factor, 0.00003 * factor


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def bind(path, expected, resume):
    """A new directory is also valid on resume after a pre-stage interruption."""
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Run identity or inputs changed: {path}")
    else:
        write_json(path, expected)


def save_record(path, binding, value):
    """Publish the tensor last. A crash before rename leaves no completed record."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(value, tmp)
    write_json(path.with_suffix(".json"), dict(binding=binding, sha256=digest(tmp)))
    tmp.replace(path)


def load_record(path, binding, location="cpu"):
    info = json.loads(path.with_suffix(".json").read_text())
    if info["binding"] != binding or info["sha256"] != digest(path):
        raise ValueError(f"Record identity or checksum mismatch: {path}")
    return torch.load(path, weights_only=True, map_location=location)
