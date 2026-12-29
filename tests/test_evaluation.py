# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Check paired requests, interruptions, timing isolation and actual backbone calls."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from badiff import evaluate, quality
from badiff.codec import Delivery
from badiff.common import CAPS


class Engine:
    def __init__(self, steps=100):
        self.horizon = steps
        self.native = SimpleNamespace(net=torch.nn.Identity())
        self.requests = []

    def _run(self, seed, cap, length):
        self.requests.append((seed, cap))
        x = torch.full((1, 1), (seed % 53) / 100)
        for _ in range(length):
            x = self.native.net(x)
        return x

    def teacher(self, seed):
        return self._run(seed, None, self.horizon)

    def generate(self, seed, cap, rule):
        x = self._run(seed, cap, 23)
        return (x,), dict(calls=rule(), pos=80), None


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    def features(path, count, net, device):
        assert count == 4096
        return torch.randn(24, 2048, generator=torch.Generator().manual_seed(count))

    def encode(raw, cap, required):
        assert not required
        return Delivery(raw, b"x" * cap, 1)

    monkeypatch.setattr(evaluate, "encode", encode)
    monkeypatch.setattr(evaluate, "real_features", features)
    monkeypatch.setattr(evaluate, "encoder", lambda device: lambda x: (x.expand(1, 2048),))
    monkeypatch.setattr(evaluate, "REQUESTS", 8)
    monkeypatch.setattr(quality, "COUNTS", (4, 8))
    args = SimpleNamespace(
        identity="1" * 64,
        model="ddim",
        dataset="celeba",
        steps=100,
        resume=False,
        checkpoint=tmp_path / "steps-100",
        reference=tmp_path,
        count=4,
    )
    return args, Engine(), lambda: 23, torch.device("cpu")


def test_forward_counts_and_full_endpoint_reuse(inputs):
    args, engine, rule, device = inputs
    net = evaluate.encoder(device)
    rows, features = evaluate.measure(engine, rule, net, 37, device)
    assert engine.requests.count((37, None)) == 1
    assert len(engine.requests) == 1 + len(CAPS)
    for cap in CAPS:
        assert engine.requests.count((37, cap)) == 1
        for arm, calls in (("full", 100), ("badiff", 23)):
            assert rows[str(cap)][arm] == dict(calls=calls, bytes=cap, attempts=1)
            assert f"{arm}_{cap}" in features
    assert not engine.native.net._forward_pre_hooks
    with pytest.raises(ValueError, match="forward count"):
        evaluate.measure(engine, lambda: 80, net, 37, device)
    assert not engine.native.net._forward_pre_hooks


def test_progressive_quality_and_identity(inputs):
    args, engine, rule, device = inputs
    quality.run(*inputs)
    args.count = 8
    quality.run(*inputs)
    seeds = [s for s, cap in engine.requests if cap is None]
    assert seeds == list(range(evaluate.START, evaluate.START + 8))
    for n in (4, 8):
        path = args.checkpoint / f"quality/fid-{n}.json"
        report = json.loads(path.read_text())
        assert report["requests"] == n and report["steps"] == 100
        assert len(report["rates"]) == 5
        for row in report["rates"]:
            assert row["paired"]["n"] == n and row["paired"]["delta"] == 0
            assert row["arms"]["full"]["calls"] == 100
            assert row["arms"]["badiff"]["calls"] == 23
            assert row["calls_percent"] == -77
            assert "speedup" not in row
    args.identity = "2" * 64
    with pytest.raises(ValueError, match="identity"):
        quality.run(*inputs)
    args.identity = "1" * 64
    (args.checkpoint / "quality" / f"{evaluate.START}.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        quality.run(*inputs)


def test_evaluation_restart(inputs, monkeypatch):
    args, engine, rule, device = inputs
    output = args.checkpoint / "eval.json"
    measure = evaluate.measure

    def interrupt(engine, rule, net, seed, device, **kwargs):
        if seed == evaluate.START + 3:
            raise InterruptedError
        return measure(engine, rule, net, seed, device, **kwargs)

    monkeypatch.setattr(evaluate, "measure", interrupt)
    with pytest.raises(InterruptedError):
        evaluate.run(*inputs)
    assert not output.exists()
    args.resume = True
    measured = Mock(wraps=measure)
    monkeypatch.setattr(evaluate, "measure", measured)
    evaluate.run(*inputs)
    assert measured.call_count == 1 + evaluate.REQUESTS - 3  # An extra warmup on restart.
    results = json.loads(output.read_text())
    assert len(results["rates"]) == 5 and results["timing"]
    for rate in results["rates"]:
        assert rate["paired"]["n"] == evaluate.REQUESTS
        assert rate["arms"]["full"]["calls"] == args.steps
        assert rate["speedup"] > 0 and rate["generation_speedup"] > 0
    assert len(list(output.with_suffix(".samples").glob("*.pt"))) == evaluate.REQUESTS


def test_discard_and_retry_whole_seed_on_gpu_contention(monkeypatch):
    device = torch.device("cuda:2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(evaluate.os, "getpid", lambda: 10)
    both, own = "10\n22\n", "10\n"
    query = Mock(side_effect=[both, own, both, own, own, "22\n"])
    monkeypatch.setattr(evaluate.subprocess, "check_output", query)
    pause = Mock()
    monkeypatch.setattr(evaluate, "sleep", pause)
    run = Mock(side_effect=[({}, "busy"), ({}, "clean")])
    monkeypatch.setattr(evaluate, "measure", run)
    times, sample = evaluate._isolated_measure(None, None, None, 7, device)
    assert (times["discarded"], sample) == (1, "clean")
    assert run.call_count == 2 and pause.call_count == 2
    assert query.call_args.args[0][2] == "2"
    with pytest.raises(RuntimeError, match="Cannot verify"):
        evaluate._other_processes(device)


def test_quality_shards_share_an_exact_seed_interval(inputs, monkeypatch):
    """Simulate three ranks with uneven shards, including a milestone boundary."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, local

    args, _, rule, device = inputs
    args.count = 8
    world = 3
    workers = local()
    barrier = Barrier(world, timeout=20)
    monkeypatch.setattr(
        evaluate,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            get_rank=lambda: workers.rank,
            get_world_size=lambda: world,
            barrier=barrier.wait,
        ),
    )

    def run_rank(rank):
        workers.rank = rank
        engine = Engine()
        quality.run(args, engine, rule, device)
        return [s for s, cap in engine.requests if cap is None]

    with ThreadPoolExecutor(world) as pool:
        groups = list(pool.map(run_rank, range(world)))
    assert all(groups)
    seeds = sorted(seed for group in groups for seed in group)
    assert seeds == list(range(evaluate.START, evaluate.START + args.count))
    report = json.loads((args.checkpoint / "quality/fid-8.json").read_text())
    assert all(row["paired"]["n"] == 8 for row in report["rates"])


def test_grid_mismatch_is_rejected_before_scoring(inputs):
    args, *_ = inputs
    args.steps = 500
    with pytest.raises(ValueError, match="step count"):
        quality.run(*inputs)
    assert not args.checkpoint.exists()
