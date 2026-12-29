# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Verify paired FID and call statistics independently of model generation."""

import pytest
import torch

from badiff import evaluate
from badiff.common import CAPS
from badiff.metrics import FidReference


@pytest.fixture
def cohort():
    cap = CAPS[0]
    x = torch.randn(20, 2048, generator=torch.Generator().manual_seed(5))
    samples = {}
    for i, vector in enumerate(x):
        rows = {str(cap): dict(badiff=dict(bytes=cap, calls=25), full=dict(bytes=cap, calls=100))}
        features = {"native": vector}
        for label in ("raw_", "badiff_", "full_"):
            features[label + str(cap)] = vector
        samples[i] = rows, features
    return samples, FidReference(x), cap


def test_pairing_and_units(cohort):
    samples, ref, cap = cohort
    for i, arm in enumerate(("badiff", "full")):
        rows, vectors = samples[i]
        rows[str(cap)][arm]["bytes"] = 0
        rows[str(cap)]["badiff"]["calls"] = 35
        del vectors[arm + "_" + str(cap)]
    samples[0][0][str(cap)]["full"]["bytes"] = 1
    row = evaluate.summarize(samples, cap, ref)
    assert row["paired"]["n"] == 18 and row["raw"]["n"] == 20
    assert row["paired"]["delta"] == 0
    assert row["paired"]["paired_jackknife_95"] == [0.0, 0.0]
    for arm in row["arms"].values():
        assert arm["delivered"] == 19 and arm["delivery_rate"] == 0.95
        assert arm["actual_bpp"] == row["target_bpp"] == 0.75
    badiff = row["arms"]["badiff"]
    assert badiff["calls"] == 26 and badiff["paired_calls"] == 25
    assert row["delta_calls"] == -74 and row["calls_percent"] == -74
    assert "speedup" not in row


def test_no_deliveries(cohort):
    samples, ref, cap = cohort
    for rows, vectors in samples.values():
        rows[str(cap)]["full"]["bytes"] = 0
        del vectors["full_" + str(cap)]
    row = evaluate.summarize(samples, cap, ref)
    assert row["paired"]["n"] == 0 and row["paired"]["delta"] is None
    assert row["arms"]["badiff"]["paired_calls"] is None
    assert row["arms"]["full"]["actual_bpp"] is None
    assert row["calls_percent"] == -75


def test_decoded_delta_sign(cohort):
    samples, ref, cap = cohort
    for _, vectors in samples.values():
        vectors["full_" + str(cap)] = vectors["native"] + 0.25
    row = evaluate.summarize(samples, cap, ref)
    assert row["paired"]["delta"] == pytest.approx(-128.0, abs=1e-3)
    assert row["paired"]["paired_jackknife_95"][1] < 0
    assert row["raw"]["delta"] == 0


@pytest.mark.parametrize("item", [dict(calls=0), dict(bytes=0), dict(bytes=CAPS[0] + 1)])
def test_inconsistent_record(cohort, item):
    samples, ref, cap = cohort
    samples[1][0][str(cap)]["full"].update(item)
    with pytest.raises(ValueError):
        evaluate.summarize(samples, cap, ref)
