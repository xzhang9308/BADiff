# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Synthetic local fixtures exercise all supported input layouts without model downloads."""

import json
import re
from zipfile import ZipFile

import pytest

from badiff import assets
from badiff.common import digest


def test_registered_weights():
    assert set(assets.PUBLIC) == {
        (dataset, model)
        for dataset in ("celeba", "church", "bedroom", "ffhq")
        for model in ("ddim", "ldm", "dit")
        if (dataset, model) != ("ffhq", "ddim")
    }
    assert len(assets.EXTENDED) == 7
    for files in [*assets.PUBLIC.values(), assets._ARCHIVES]:
        assert files and all(re.fullmatch(r"[a-f0-9]{64}", h) for h in files.values())
    assert len({assets.PUBLIC[k]["model.pth"] for k in assets.PUBLIC if k[1] == "dit"}) == 4


@pytest.mark.parametrize(("dataset", "model"), list(assets.PUBLIC))
def test_prepare(tmp_path, monkeypatch, dataset, model):
    source = tmp_path / "input"
    vae = tmp_path / "vae"
    output = tmp_path / f"{dataset}-{model}"
    options = {}
    if model == "dit":
        options["vae"] = vae
        source = tmp_path / "transformer.pth"

    # Replace only the expected digests with digests for tiny stand-in files.
    pins = {}
    for name in assets.PUBLIC[dataset, model]:
        file = source / name
        if model == "dit":
            file = source if name == "model.pth" else vae / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
        pins[name] = digest(file)
    monkeypatch.setitem(assets.PUBLIC, (dataset, model), pins)

    if "model.ckpt" in pins:
        archive = tmp_path / "model.zip"
        with ZipFile(archive, "w") as z:
            z.write(source / "model.ckpt", "model.ckpt")
            z.writestr("ignore.txt", "unneeded")
        source = archive
        monkeypatch.setitem(assets._ARCHIVES, dataset, digest(archive))

    receipt = assets.prepare(dataset, model, source, output, **options)
    assert assets.verify_backbone(output, dataset, model) == receipt
    manifest = output / "assets.json"
    assert manifest.exists() == ((dataset, model) in assets.EXTENDED)
    with pytest.raises(FileExistsError):
        assets.prepare(dataset, model, source, output, **options)

    # Neither a replacement checkpoint nor an edited receipt can change the pin.
    name = next(iter(pins))
    (output / name).write_bytes(b"changed")
    if manifest.exists():
        record = json.loads(manifest.read_text())
        record["files"][name] = digest(output / name)
        manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        assets.verify_backbone(output, dataset, model)


def test_staging_rejects_mixups(tmp_path):
    with pytest.raises(ValueError, match="Unsupported backbone"):
        assets.prepare("ffhq", "ddim", tmp_path, tmp_path / "ffhq-ddim")
    with pytest.raises(ValueError, match="celeba-ldm"):
        assets.prepare("celeba", "ldm", tmp_path, tmp_path / "church-ldm")
    with pytest.raises(ValueError, match="--vae"):
        assets.prepare("ffhq", "dit", tmp_path, tmp_path / "ffhq-dit")
    out = tmp_path / "bedroom-ldm"
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Wrong CompVis archive"):
        assets.prepare("bedroom", "ldm", archive, out)
    assert not out.exists()
