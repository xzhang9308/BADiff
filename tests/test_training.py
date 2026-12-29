# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""CPU coverage for shared warmup, on-policy learning and stop calibration."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from badiff import bootstrap, calibration, grids, routing, shared as run, warmup
from badiff.codec import Delivery
from badiff.common import GRIDS, TEST
from badiff.extended import FourChannelPolicy
from badiff.router import NativeTrajectoryModel, TrajectoryModel


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(run, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(run, "rank", 0)
    monkeypatch.setattr(run, "world", 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        yield


def test_schedule_and_noise_supervision():
    seen = []
    for r in (1, 2):
        schedule = tuple(routing._schedule(r))
        assert Counter(n for n, _ in schedule) == dict.fromkeys(GRIDS, 384)
        assert len(set(schedule)) == 2688
        batches = routing._noise_batches(r, 2048)
        assert len(batches) == len(schedule[::4])
        seen.extend(np.concatenate(batches))
        assert Counter(map(run.horizon, run.round_seeds(r))) == dict.fromkeys(GRIDS, 24)
    assert sorted(seen) == list(range(2048))
    assert set(run.round_seeds(1)).isdisjoint(run.round_seeds(2))


@pytest.mark.parametrize("world", [1, 2, 4])
def test_global_mean_for_uneven_rate_shards(monkeypatch, world):
    """Emulate the sum collective for seven rate branches, one with a private gradient."""
    monkeypatch.setattr(run, "world", world)
    models, contributions = [], []
    for rank in range(world):
        monkeypatch.setattr(run, "rank", rank)
        model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1)) for _ in range(2)])
        for i in run.shard(range(7)):
            loss = (i + 1) * model[0]
            if i == 6:
                loss = loss + model[1]
            (loss * (world / 7)).backward()
        models.append(model)
        contributions.append(
            torch.cat([p.grad if p.grad is not None else torch.zeros_like(p) for p in model])
        )
    total = torch.stack(contributions).sum(0)
    monkeypatch.setattr(run.dist, "all_reduce", lambda flat: flat.copy_(total))
    for rank, model in enumerate(models):
        monkeypatch.setattr(run, "rank", rank)
        run.sync_grads(model)
        torch.testing.assert_close(torch.cat([p.grad for p in model]), torch.tensor([4.0, 1 / 7]))


def _embed(x):
    return (x.mean((2, 3)),)


def _view(family, channels, steps=150):
    source = NS(
        device=run.DEVICE,
        scheduler=NS(init_noise_sigma=1, final_alpha_cumprod=torch.tensor(1.0)),
        alpha=torch.linspace(0.999, 0.1, 1000),
        initial=lambda seed: torch.randn(1, channels, 16, 16) * 0.3,
    )
    native = grids._view(source, family, steps)
    if family == "ddim":
        native.step = lambda x, i: (0.3 * x, native.scheduler.step(0.3 * x, native.times[i], x))
        policy = TrajectoryModel(native)
    else:
        native.epsilon = lambda x, t: 0.25 * x
        native.decode = lambda x: x[:, :3].tanh()
        native.encode = lambda x: x if channels == 3 else torch.cat((x, x[:, :1]), 1)
        policy = (NativeTrajectoryModel if channels == 3 else FourChannelPolicy)(native)
    return NS(horizon=steps, native=native, policy=policy)


@pytest.mark.parametrize("family,channels", [("ddim", 3), ("ldm", 3), ("ldm", 4), ("dit", 4)])
def test_controller_labels_and_gradients(monkeypatch, family, channels):
    monkeypatch.setattr(run, "FAMILY", family)
    monkeypatch.setattr(run, "LATENT", family != "ddim")
    monkeypatch.setattr(routing, "networks", lambda: (_embed, F.l1_loss))
    monkeypatch.setattr(bootstrap, "_fixed_bytes", lambda pixels: 4123)

    def codec(raw, cap, required):
        assert not required
        return Delivery(raw, b"image", 1)

    monkeypatch.setattr(routing, "encode", codec)
    monkeypatch.setattr(routing, "encode_cpu", codec)
    view = _view(family, channels)
    full = torch.randint(0, 256, (3, 16, 16), dtype=torch.uint8)
    teacher = dict(full_rgb=full, full_native=view.native.initial(1)[0])
    cap = 3179
    pair, failed = routing._target(teacher, cap)
    assert not failed
    with ThreadPoolExecutor(max_workers=2) as pool:
        trainer = routing.Trainer(view, pool, 4)
        rows = trainer.collect(1, cap, pair)
        assert not trainer.pending
    assert len(rows) == 7 and rows[-1]["index"] == view.horizon - 1
    assert rows[0]["clean"].shape[1:] == (channels, 16, 16)
    opt = routing._optimizer(view.policy)
    opt.zero_grad(set_to_none=True)
    rng = np.random.default_rng(1)
    loss, image = trainer._loss(cap, pair, rows[0], rng)
    refs = torch.rand(5, 3)
    semantic, delivered = trainer.semantic(
        image, refs[:1], refs.clone(), 0, torch.zeros(3), torch.eye(3), cap
    )
    assert delivered
    noise = trainer._noise_loss(image.detach(), cap, 20, rng)
    assert torch.isfinite(noise) and noise.requires_grad
    (loss + noise + semantic).backward()
    for p in (view.policy.router.geometry.weight, view.policy.router.spans.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    opt.step()


@pytest.mark.parametrize("family,channels,side", [("ddim", 3, 256), ("ldm", 3, 64), ("dit", 4, 32)])
def test_warmup_native_shapes_and_delivery_fallback(monkeypatch, family, channels, side):
    monkeypatch.setattr(run, "LATENT", family != "ddim")
    view = _view(family, channels)
    shape = (channels, side, side)
    if run.LATENT:
        view.native.decode = lambda z: F.interpolate((z[:, :3] / 4).tanh(), size=256)

    def read(key, mmap):
        seed = int(key.split("/")[-1])
        cap = run.budgets(seed)[0]
        goal = torch.full(shape, 2.0 + 2 * (seed % 2), dtype=torch.float16)
        if not run.LATENT:
            goal = goal / 5
        rgb = torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8)
        pair = dict(full_native=goal, full_rgb=rgb, budgets={})
        sample = (seed, cap, 0.5, goal / 2, rgb)
        return dict(
            seed=seed,
            steps=run.horizon(seed),
            pair=pair,
            samples=[sample] * 20,
            lengths=[(4500, 3500, 2700)] * 20,
            failed_caps=[cap],
        )

    monkeypatch.setattr(warmup, "read", read)
    pairs, rows, sizes = warmup.examples(run.TEACHERS[:2], shape)
    assert all(next(iter(pair["budgets"].values())) is pair["full_rgb"] for pair in pairs.values())
    rows, sizes = rows[::20], sizes[::20]
    bootstrap._fit_rates(view.policy, rows, sizes, 2)
    adapter = view.policy.adapter
    warmup.fit_prior(adapter.delivery, pairs, rows, sizes, F.l1_loss, steps=1)
    warmup.distill(adapter, _embed, pairs, rows, steps=1, backbone=view.native)
    if run.LATENT:
        torch.testing.assert_close(adapter.center, torch.full_like(adapter.center, 3))
        torch.testing.assert_close(adapter.scale, torch.ones_like(adapter.scale))
    assert any(p.grad is not None and p.grad.norm() > 0 for p in adapter.denoiser.parameters())


def test_pipelined_calibration_including_failures(monkeypatch):
    target = torch.ones(1, 3, 1, 1)

    def trace(seed, cap):
        for calls, pos in enumerate((238, 245, 350), 70):
            yield dict(
                pos=pos,
                calls=calls,
                images=(target * (pos / 350),),
                control=torch.full((1, calibration.WIDTH), pos),
            )

    def codec(x, cap, required):
        assert not required
        if cap == 7378 or x.mean() < 0.69:
            return Delivery(None, b"", 8)
        return Delivery(target, b"one", 1)

    monkeypatch.setattr(calibration, "encode_cpu", codec)
    engine = NS(horizon=350, teacher=lambda seed: target, exit_trace=trace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        row = calibration._observe(engine, 10, (2500, 7378), _embed, F.l1_loss, pool, 4)
    assert row["failures"] == [1, 3]
    assert row["x"][:, 0].tolist() == [238, 245, 238, 245]
    assert row["y"].tolist() == [False, True, False, False]


def test_equal_trajectory_weights_and_held_out_horizon():
    x = torch.zeros(5, calibration.WIDTH)
    x[0, -1] = 1
    row = dict(x=x, y=x[:, -1].bool(), caps=(3012, 14081), lengths=[1, 4], failures=[0, 1])
    rule = calibration.fit_rule(row for _ in range(65))
    assert rule["positive"] == pytest.approx(0.5)
    assert rule["center"][-1] == pytest.approx(0.5)
    assert rule["candidate_exits"] == 65 * 7
    for n in TEST:
        decide = calibration.decision(rule, n, "cpu")
        boundary = (n * 68 + 99) // 100
        assert not decide(x[0], boundary - 1, 10)
        assert decide(x[0], boundary, 10)
        assert not decide(x[1], boundary, 10)
