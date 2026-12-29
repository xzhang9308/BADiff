# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Exercise initialization, resuming a capture and fitting a shared tail on CPU."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from badiff import joint, shared as run
from badiff.codec import Delivery


class _Engine:
    def __init__(self, n, model, width):
        self.horizon, self.model = n, model
        self.native = SimpleNamespace(device=torch.device("cpu"))
        self.policy = nn.Identity()
        self.width = width
        if width == 4:
            self.teacher_native = lambda seed: torch.tensor([[2.4, 1.0 + 0.1 * seed, -2.0, 0.4]])

    def teacher(self, seed):
        return torch.tensor([[0.01 * seed + 0.2, 0.03 * seed + 0.1, -0.25]])

    def _target(self, seed):
        return self.teacher_native(seed) if self.width == 4 else self.teacher(seed)

    def _readout(self, clean, pos, cap):
        if self.width == 4:
            return (self.model.head(self.native, clean, cap, pos / self.horizon),)
        return (self.model.head(clean, cap, pos / self.horizon, self.horizon),)

    def generate(self, seed, cap, decide, capture):
        frame = dict(horizon=self.horizon, pos=self.horizon)
        return self.replay(frame, seed, cap), {}, frame

    def replay(self, frame, seed, cap):
        clean = self.model.film[0](self._target(seed) + cap / 1e5)
        return self._readout(clean, frame["pos"], cap)

    def mid_loss(self, frame, seed, cap, target):
        torch.testing.assert_close(target, self._target(seed))
        return F.smooth_l1_loss(self.model.film[0](target), target)


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(3))

    def forward(self, *args):
        x = args[0] if isinstance(args[0], torch.Tensor) else args[1]
        return x[:, :3] / 4 + self.offset


@pytest.mark.parametrize("width", [3, 4])
def test_fitting_and_reusing_completed_stages(monkeypatch, width):
    monkeypatch.setattr(run, "world", 1)
    monkeypatch.setattr(run, "rank", 0)
    monkeypatch.setattr(run, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(joint, "GRIDS", (100, 150))
    monkeypatch.setattr(joint, "INIT", range(3))
    monkeypatch.setattr(joint, "TAIL", range(3, 7))
    monkeypatch.setattr(joint, "horizon", lambda s: 100 + 50 * (s % 2))
    monkeypatch.setattr(joint, "networks", lambda: (lambda x: (x,), F.l1_loss))
    monkeypatch.setattr(joint.init, "_log_bytes", lambda policy, x: x.mean() + 8)
    monkeypatch.setattr(joint, "decision", lambda *args: None)

    def engines(state):
        model = nn.Module()
        model.head = _Head()
        model.film = nn.ModuleList([nn.Linear(width, width, bias=False)])
        with torch.no_grad():
            model.film[0].weight.copy_(torch.eye(width) * 0.7)
        if "model" in state:
            model.load_state_dict(state["model"])
        return {n: _Engine(n, model, width) for n in joint.GRIDS}

    def codec(image, cap, required):
        assert not required
        if cap < 4096:
            return Delivery(None, b"", 1)
        return Delivery(image, b"image", 1)

    records = dict(route2={}, basis=(torch.zeros(3), torch.eye(3)), stop={})

    def save(name, data):
        assert name not in records
        records[name] = deepcopy(data)

    monkeypatch.setattr(joint, "engines", engines)
    monkeypatch.setattr(joint, "encode", codec)
    monkeypatch.setattr(joint, "encode_cpu", codec)
    monkeypatch.setattr(joint, "save", save)
    monkeypatch.setattr(joint, "read", lambda k, *args: records[k])
    monkeypatch.setattr(joint, "present", records.__contains__)

    joint.initialize()
    joint.capture()
    first = records["tail/3"]
    assert first[first["caps"][0]]["feature"] is None
    assert all(first[c]["size"] > 0 for c in first["caps"][1:])
    del records["tail/4"]
    joint.capture()
    assert records["tail/3"] is first and "tail/4" in records
    joint.fit()
    joint.initialize()
    joint.fit()
    initial = records["initial"]["model"]
    start = records["init-start"]["model"]
    assert not torch.equal(initial["film.0.weight"], start["film.0.weight"])
    if width == 4:
        assert "refresh/0" not in records
        torch.testing.assert_close(initial["head.offset"], start["head.offset"])
        assert records["init/0"][run.budgets(0)[0]]["clean"].max() > 1
    else:
        assert "refresh/0" in records
    for key, value in records["joint"]["model"].items():
        assert torch.isfinite(value).all() and not torch.equal(value, initial[key])


def test_failed_delivery_invalidates_stale_population_entry():
    bank = joint.Bank(3, torch.zeros(2), torch.eye(2))
    bank.update(0, torch.ones(2))
    bank.update(0, None)
    assert not bank.valid.any()
    assert bank.distance(1, torch.ones(2)) == 0
    value = torch.tensor([0.32, 0.71], requires_grad=True)
    bank.distance(2, value).backward()
    assert torch.isfinite(value.grad).all() and value.grad.norm() > 0
