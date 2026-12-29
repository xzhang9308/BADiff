# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Exercise the joint training and sampling interfaces without model downloads."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from badiff import __main__ as cli
from badiff import codec, protocol
from badiff.common import TEST


def test_recipes(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["badiff", "list"])
    cli.main()
    recipes = capsys.readouterr().out.splitlines()
    assert len(recipes) == 11
    assert set(protocol.settings()) == set(protocol.PUBLIC)
    assert recipes == [f"--model {m} --dataset {d}" for d, m in protocol.settings()]
    for recipe in recipes:
        train = cli.parse_args(["start", *recipe.split()])
        assert not hasattr(train, "steps")
        group = f"{train.dataset}-{train.model}"
        assert train.run == Path("runs") / group
        assert train.data == Path("data") / train.dataset
        assert train.backbone == Path("assets") / group
        for steps in TEST:
            args = cli.parse_args(["quality", *recipe.split(), "--steps", str(steps)])
            assert args.run == train.run and args.count == 2048


@pytest.mark.parametrize(
    "case",
    [
        "start --model ddim --dataset ffhq",
        "start --model dit --dataset church --steps 100",
        "start --model unknown --dataset church",
        "quality --model ldm --dataset church --steps 50",
        "sample --model dit --dataset ffhq --steps 500 --bpp 1 --output a.png",
        *[
            f"sample --model ldm --dataset bedroom --steps 200 --output a.jxl --bpp {rate}"
            for rate in ("0.2499", "2.001", "NaN", "inf", "wrong")
        ],
    ],
)
def test_bad_recipe(case):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(case.split())
    assert error.value.code == 2


@pytest.mark.parametrize(
    "bpp,cap",
    [
        ("0.25", 2048),
        ("0.74999999999999999999999999999", 6143),
        ("1.13", 9256),
        ("1.25", 10240),
        ("2", 16384),
    ],
)
def test_byte_limit(tmp_path, monkeypatch, bpp, cap):
    path = tmp_path / "image.jxl"
    args = cli.parse_args(
        [
            "sample",
            "--model",
            "dit",
            "--dataset",
            "ffhq",
            "--steps",
            "500",
            "--bpp",
            bpp,
            "--output",
            str(path),
        ]
    )
    assert args.cap == cap

    def generate(seed, limit, decide):
        assert seed == 19300000 and limit == cap
        return ("rgb",), {"calls": 7, "pos": 360}, None

    def encode(raw, limit):
        assert raw == "rgb" and limit == cap
        return SimpleNamespace(packet=b"sample")

    monkeypatch.setattr(codec, "encode", encode)
    engine = SimpleNamespace(generate=generate)
    cli.sample(engine, None, args)
    assert path.read_bytes() == b"sample"
    with pytest.raises(FileExistsError):
        cli.sample(engine, None, args)
