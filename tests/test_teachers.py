# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Verify teacher collection, serialization and reuse with synthetic latent inputs."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from badiff import grids, shared, teachers, warmup
from badiff.codec import Delivery


def test_collect_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "ROOT", tmp_path)
    monkeypatch.setattr(shared, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(shared, "world", 1)
    monkeypatch.setattr(shared, "rank", 0)
    monkeypatch.setenv("BADIFF_CODEC_WORKERS", "2")
    (tmp_path / "recipe.json").write_text("{}")
    shared.save("basis", torch.ones(1))
    seeds = shared.TEACHERS[:2]
    monkeypatch.setattr(teachers, "TEACHERS", seeds)

    def initial(seed):
        return torch.full((1, 4, 32, 32), 0.1)

    source = SimpleNamespace(
        device=shared.DEVICE,
        initial=initial,
        epsilon=lambda x, t: x * 0.1,
        decode=lambda x: F.interpolate(x[:, :3], size=(256, 256)),
    )
    views = {n: SimpleNamespace(native=grids._view(source, "dit", n)) for n in shared.GRIDS}
    monkeypatch.setattr(teachers, "engines", lambda: views)
    monkeypatch.setattr(teachers, "measure", lambda *args: (1000, 1100, 1200))

    def encode(raw, cap, required):
        assert not required and raw.device.type == "cpu"
        if cap < 4096:
            return Delivery(None, b"", 1)
        return Delivery(raw, b"example", 1)

    monkeypatch.setattr(teachers, "encode_cpu", encode)
    teachers.collect()
    pairs, samples, lengths = warmup.examples(seeds, (4, 32, 32))
    assert len(pairs) == 2 and len(samples) == 40 and lengths.shape == (40, 3)
    for seed in seeds:
        low = shared.budgets(seed)[0]
        assert shared.read(f"teachers/{seed}")["failed_caps"] == [low]
        assert torch.equal(pairs[seed]["budgets"][low], pairs[seed]["full_rgb"])
    monkeypatch.setattr(teachers, "engines", lambda: pytest.fail("Repeated a completed collection"))
    teachers.collect()
