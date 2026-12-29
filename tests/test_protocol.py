# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Check reproducible joint sampling, run isolation and recovery with synthetic records."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from badiff import __main__ as cli, pipeline, protocol, shared
from badiff.common import ALLOWED, GRIDS, TEST


@pytest.fixture
def training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(protocol, "codec_hashes", lambda: {"cjxl": "checked"})
    monkeypatch.setattr(protocol, "verify_backbone", lambda *args: {"weights": "checked"})
    monkeypatch.setattr(protocol, "verified_files", lambda *args: [])
    for key in ("DEVICE", "ROOT", "MODEL", "DATA", "FAMILY", "DATASET", "LATENT", "world", "rank"):
        monkeypatch.setattr(shared, key, getattr(shared, key))
    args = cli.parse_args("start --model ddim --dataset celeba".split())
    args.data.mkdir(parents=True)
    (args.data / "splits.json").write_text("{}")
    shared.configure(args, "cpu")
    protocol.bind_run(args)
    return args


def test_balanced_grids_and_budgets():
    assert GRIDS == (100, 150, 200, 250, 300, 350, 400)
    populations = (shared.TEACHERS, shared.INIT, shared.CAL, shared.TAIL, shared.RECAL)
    assert sum(map(len, populations)) == len(set().union(*populations))
    for seeds in (*populations, shared.round_seeds(1), shared.round_seeds(2)):
        assert Counter(map(shared.horizon, seeds)) == {n: len(seeds) // 7 for n in GRIDS}
    assert not set(shared.round_seeds(1)).intersection(shared.round_seeds(2))
    caps = [shared.budgets(s) for s in shared.TEACHERS]
    assert caps == [shared.budgets(s) for s in shared.TEACHERS]
    assert all(tuple(c // 2048 for c in row) == tuple(range(1, 8)) for row in caps)
    assert len(set().union(*caps)) > 2000


def test_recipe_isolation(training, tmp_path, monkeypatch):
    manifest = json.loads((training.run / "recipe.json").read_text())
    assert str(tmp_path) not in json.dumps(manifest)
    assert set(manifest["grids"]) == set(map(str, GRIDS))
    with pytest.raises(FileExistsError):
        protocol.bind_run(training)
    training.resume = True
    protocol.bind_run(training)
    with pytest.raises(ValueError, match="workers"):
        protocol.bind_run(training, world=2)
    for model, dataset in (("ldm", "celeba"), ("ddim", "bedroom")):
        args = SimpleNamespace(**{**vars(training), "model": model, "dataset": dataset})
        with pytest.raises(ValueError, match="model"):
            protocol.bind_run(args)
    monkeypatch.setattr(protocol, "codec_hashes", lambda: {"cjxl": "changed"})
    with pytest.raises(ValueError, match="codec"):
        protocol.bind_run(training)


def test_export_and_reuse_without_training_data(training, monkeypatch):
    shared.save("joint", dict(policy={"value": torch.ones(1)}, model={}))
    shared.save(
        "final_stop", dict(center=[0.0] * 41, scale=[1.0] * 41, coefficient=[0.0] * 41, offset=1.0)
    )
    requested = []

    def views(state, grids, testing):
        assert testing and state["policy"]["value"].item() == 1
        requested.append(grids)
        policy = SimpleNamespace(check_grid=lambda native: None)
        return {n: SimpleNamespace(native=n, policy=policy) for n in grids}

    monkeypatch.setattr(shared, "engines", views)
    pipeline.export()
    assert requested == [TEST]
    training.data.rename("unavailable")
    for n in (100, 200, 500):
        args = cli.parse_args(
            f"sample --model ddim --dataset celeba --steps {n} "
            "--bpp 1.13 --output test.jxl".split()
        )
        protocol.bind_run(args)
        assert args.identity.startswith(training.identity + "-")
        assert args.checkpoint == training.run / f"steps-{n}"
        engine, rule = pipeline.restore(n)
        assert engine.native == n and rule(torch.zeros(1, 41), n, n)
    assert requested[1:] == [(100,), (200,), (500,)]
    state = shared.read("shared")
    assert state["byte_range"] == [ALLOWED.start, ALLOWED.stop - 1]
    with pytest.raises(ValueError):
        protocol.check_state(state, shared.binding(), "dit", "celeba")
    with shared.path("shared").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        pipeline.restore(500)


def test_restart_validates_each_completed_output(training, monkeypatch):
    assert [name for name, _ in pipeline.stages()] == [
        "warm",
        "route1",
        "route2",
        "initial",
        "stop",
        "joint",
        "final_stop",
        "shared",
    ]
    events = []

    def warm():
        events.append("warm")
        shared.save("warm", {"w": torch.ones(1)})

    def interrupted():
        events.append("fit")
        raise InterruptedError

    monkeypatch.setattr(pipeline, "stages", lambda: [("warm", [warm]), ("route1", [interrupted])])
    for _ in range(2):
        with pytest.raises(InterruptedError):
            pipeline.start()
    assert events == ["warm", "fit", "fit"]
    shared.path("warm").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="damaged"):
        pipeline.start()
