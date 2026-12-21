# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Exercise the public interfaces with synthetic files and no network or GPU."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from badiff import __main__ as cli
from badiff import __version__, codec, protocol, quality
from badiff.common import CAPS, stage_seed
from badiff.seeds import STAGE_SEEDS


def test_list_recipes(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["badiff", "list"])
    cli.main()
    assert capsys.readouterr().out.splitlines() == [
        f"--model {model} --dataset {dataset} --steps {steps}"
        for model in ("ddim", "ldm", "dit")
        for steps in (100, 200, 500)
        for dataset in ("celeba", "church", "bedroom", "ffhq")
        if (dataset, model) != ("ffhq", "ddim")
    ]


def test_public_recipes_and_reference_seeds():
    stages = (
        "smoke-controller",
        "smoke-joint",
        "smoke-trajectory",
        "controller",
        "bootstrap",
        "router",
        "initialize",
        "initialize-weights",
        "initialize-trajectories",
        "initialize-fidelity",
        "initialize-semantic",
        "initialize-distribution",
        "initialize-joint",
        "initialize-refine",
        "initialize-recapture",
        "joint-weights",
        "joint-order",
        "calibration",
        "tails",
    )
    assert set(protocol.PUBLIC) == set(protocol.BLOCKS) == set(STAGE_SEEDS)
    table = []
    runs = set()
    for dataset, model, steps in protocol.settings():
        group = dataset, model, steps
        args = cli.parse_args(
            ["start", "--dataset", dataset, "--model", model, "--steps", str(steps)]
        )
        assert args.backbone == Path("assets") / f"{dataset}-{model}"
        assert args.data == Path("data") / dataset
        runs.add(args.run)
        table.append(
            [
                *group,
                protocol.teacher_seeds(*group).start,
                *[stage_seed(*group, key) for key in stages],
            ]
        )
    assert len(table) == len(runs) == 33
    assert hashlib.sha256(json.dumps(table).encode()).hexdigest() == (
        "649a6fe95662214518daa80eee20bcf8eab1836e8140205faceb7f697f8c74f9"
    )


@pytest.mark.parametrize(
    "case",
    [
        "start --model ddim --dataset ffhq --steps 100",
        "start --model unknown --dataset church --steps 500",
        "start --model dit --dataset unknown --steps 200",
        "start --model ldm --dataset church --steps 50",
        "sample --model dit --dataset ffhq --steps 500 --bpp 1 --output a.png",
        "sample --model ldm --dataset bedroom --steps 200 --bpp 0.1 --output a.jxl",
    ],
)
def test_bad_recipe(case):
    with pytest.raises(SystemExit) as err:
        cli.parse_args(case.split())
    assert err.value.code == 2


def test_portable_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(protocol, "codec_hashes", lambda: {"cjxl": "verified"})
    monkeypatch.setattr(protocol, "verify_backbone", lambda *args: {"weights": "verified"})
    monkeypatch.setattr(protocol, "verified_files", lambda *args: [])
    options = "--model ddim --dataset celeba --steps 100".split()
    args = cli.parse_args(["start", *options])
    args.data.mkdir(parents=True)
    (args.data / "splits.json").write_text("{}")
    protocol.bind_run(args)
    manifest = (args.run / "identity.json").read_text()
    assert json.loads(manifest)["version"] == __version__
    assert str(tmp_path) not in manifest
    args.data.rename("unavailable")
    sampling = cli.parse_args(["sample", *options, "--bpp", "1.25", "--output", "a.jxl"])
    protocol.bind_run(sampling)
    assert args.identity == sampling.identity
    monkeypatch.setattr(protocol, "codec_hashes", lambda: {"cjxl": "changed"})
    with pytest.raises(ValueError, match="codec"):
        protocol.bind_run(sampling)


def test_single_sample(tmp_path, monkeypatch):
    out = tmp_path / "sample.jxl"
    args = cli.parse_args(
        [
            "sample",
            "--model",
            "dit",
            "--dataset",
            "ffhq",
            "--steps",
            "200",
            "--bpp",
            "1.25",
            "--output",
            str(out),
        ]
    )

    def generate(seed, cap, decide):
        assert seed == 19300000 and cap == 10240
        return ("rgb",), {"calls": 7, "pos": 180}, None

    engine = SimpleNamespace(generate=generate)
    monkeypatch.setattr(codec, "encode", lambda image, cap: SimpleNamespace(packet=b"sample"))
    cli.sample(engine, None, args)
    assert out.read_bytes() == b"sample"
    with pytest.raises(FileExistsError):
        cli.sample(engine, None, args)


def test_progressive_quality(tmp_path, monkeypatch):
    args = SimpleNamespace(
        run=tmp_path, checkpoint=tmp_path, identity="test", count=2, reference=None
    )
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(quality, "COUNTS", (2, 4))
    monkeypatch.setattr(quality, "encoder", lambda device: None)
    monkeypatch.setattr(quality, "real_features", lambda *args: torch.zeros(4, 2048))
    observed = []

    def measure(engine, decide, net, seed, device):
        observed.append(seed)
        rows = {}
        vec = {"native": torch.zeros(2048)}
        for cap in CAPS:
            rows[str(cap)] = {name: {"bytes": cap} for name in ("badiff", "full")}
            for label in ("raw_", "badiff_", "full_"):
                vec[label + str(cap)] = vec["native"]
        return rows, vec

    monkeypatch.setattr(quality, "measure", measure)
    quality.score(None, None, args, "cpu")
    args.count = 4
    quality.score(None, None, args, "cpu")
    assert observed == list(range(19300000, 19300004))
    for n in (2, 4):
        rows = json.loads((tmp_path / f"quality/fid-{n}.json").read_text())["rates"]
        assert len(rows) == 5
        assert all(r["paired"]["n"] == n and r["paired"]["delta"] == 0.0 for r in rows)
    (tmp_path / "config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError):
        quality.score(None, None, args, "cpu")
