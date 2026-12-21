# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Use the system JPEG XL tools on a synthetic RGB pattern when available."""

import shutil

import pytest
import torch

from badiff.codec import budget_boundary, encode
from badiff.common import CAPS
from badiff.probe import codec_sample


def test_byte_boundary():
    assert budget_boundary(lambda distance: 1, 1) == 0.01
    assert budget_boundary(lambda distance: 2, 1) is None
    assert budget_boundary(lambda distance: 101 if distance < 2 else 100, 100) == 2


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("cjxl", "djxl", "butteraugli_main")),
    reason="install the three libjxl tools for the integration check",
)
def test_real_codec_and_visual_probe(tmp_path):
    ramp = torch.linspace(-1, 1, 256)
    x, y = torch.meshgrid(ramp, ramp, indexing="ij")
    raw = torch.stack([x, y, x * y])[None].requires_grad_()
    for cap in CAPS:
        result = encode(raw, cap)
        assert 0 < len(result.packet) <= cap
        assert result.decoded.shape == raw.shape
        assert torch.isfinite(result.decoded).all()
    result.decoded.sum().backward()
    torch.testing.assert_close(raw.grad, torch.ones_like(raw))
    pixels = ((raw.detach()[0] + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    observed, decoded = codec_sample(tmp_path, pixels, 0, CAPS[-1])
    assert observed["delivered"] and decoded.shape == pixels.shape
    rejected, decoded = codec_sample(tmp_path, pixels, 0, 1)
    assert not rejected["delivered"] and decoded is None
