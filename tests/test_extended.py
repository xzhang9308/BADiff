# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

import pytest
import torch

from badiff import flow, grids, ldm
from badiff.common import timesteps
from badiff.extended import FourChannelPolicy
from badiff.router import modulations


def test_four_channel(native):
    assert ldm.policy_for("church-ldm") is FourChannelPolicy
    assert ldm.policy_for("celeba-dit") is FourChannelPolicy
    for dataset in ("celeba", "bedroom", "ffhq"):
        assert ldm.policy_for(f"{dataset}-ldm") is ldm.NativeTrajectoryModel
    policy = FourChannelPolicy(grids._view(native, "dit", 200))
    x = torch.randn(1, 4, 32, 32)
    out = policy.step(x, 0.4, 10240)
    assert out["control"].shape == (1, 41)
    torch.testing.assert_close(out["control"][:, 29], out["stop_logit"])
    torch.testing.assert_close(policy.hop_adjust(x, out["corrected"], 0.4, 10240, 2), x)


def test_flow():
    e = flow.Euler(timesteps(200, True))
    x, v = torch.randn(2, 4, 32, 32)
    for i, t in enumerate(e.timesteps):
        r = e.step(v, t, x)
        torch.testing.assert_close(r.prev_sample, x - v / 200)
        torch.testing.assert_close(
            r.pred_original_sample + (1 - (i + 1) / 200) * v, r.prev_sample
        )


@pytest.fixture
def native(monkeypatch, tmp_path):
    class Dummy(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, state, embedding, modulation):
            return torch.ones_like(state) * embedding[0, 0]

    monkeypatch.setattr(flow, "_load", lambda root: (Dummy(), torch.nn.Identity()))
    return ldm.native_for(tmp_path / "celeba-dit", 200, torch.device("cpu"))


def test_dit_sampling(native):
    x = native.initial(42)
    assert x.shape == (1, 4, 32, 32)
    torch.testing.assert_close(x, native.initial(42), atol=0, rtol=0)
    for i in (0, 87, 199):
        velocity, clean = ldm.raw_step(native, x, i, 42)
        torch.testing.assert_close(velocity, native.embeddings[i, 0].expand_as(x))
        torch.testing.assert_close(clean, x - (1 - i / 200) * velocity)


def test_flow_jumps(native):
    x, v = torch.randn(2, 4, 32, 32)
    for hop, (r, signal, noise) in native.transitions.items():
        for i in (0, 20, 199 - hop):
            clean = x - (1 - i / 200) * v
            torch.testing.assert_close(clean * signal[i] + noise[i] * v, x - hop / 200 * v)
            torch.testing.assert_close(
                float(r[i]), native.flow_grid.response[i, hop], rtol=1e-6, atol=1e-7
            )
            assert native.flow_grid.spans[i, hop] > 0


def test_transformer_film_sites():
    """Check real attention and AdaLN blocks with a reduced token width."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(471)
        model = flow.FlowDiT(1, width=16, depth=20, heads=2).requires_grad_(False)
        layers = modulations(16 for _ in flow.FILM_SITES)
        x, embedding, controls = torch.randn(1, 4, 32, 32), torch.randn(1, 256), torch.randn(7)
        initial = model(x, embedding)
        value = model(x, embedding, modulation=(layers, controls))
        assert value.shape == x.shape
        torch.testing.assert_close(value, initial)
        value.square().mean().backward()
        for layer in layers:
            assert layer.layers[-1].weight.grad.norm() > 0
