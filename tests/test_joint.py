# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Offline trajectory, cross-grid restore and replay checks with small frozen networks."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from badiff import compvis, ddim, flow, grids, ldm
from badiff.assets import PUBLIC
from badiff.common import GRIDS, TEST


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.config = SimpleNamespace(block_out_channels=tuple(reversed(channels)))
        blocks = [SimpleNamespace(resnets=[nn.Identity()]) for _ in channels]
        self.decoder = SimpleNamespace(up_blocks=blocks)

    def decode(self, x):
        y = x[:, :3] * 0.05
        for width, block in zip(self.channels, self.decoder.up_blocks, strict=True):
            values = y.mean(1, keepdim=True).expand(-1, width, -1, -1)
            y = y + 0.2 * block.resnets[-1](values)[:, :3]
        return SimpleNamespace(sample=y)


class UNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.config = SimpleNamespace(block_out_channels=(width, width, width))
        self.mid_block = nn.Identity()
        self.up_blocks = nn.ModuleList([nn.Identity(), nn.Identity()])

    def forward(self, state, t):
        return SimpleNamespace(sample=self.up_blocks[0](self.mid_block(state)) * 0.1)


class Transformer(nn.Module):
    """Use the LFM token width and both FiLM sites without pretrained weights."""

    def forward(self, state, embedding, modulation):
        x = state.flatten(2).transpose(1, 2).unsqueeze(-1)
        if modulation is not None:
            layers, controls = modulation
            for layer in layers:
                x = layer(x, controls)
        return x.squeeze(-1).transpose(1, 2).reshape_as(state) * embedding[:, 0] * 0.1


def diffusion_source(name):
    pixel = name.endswith("-ddim")
    kl = name == "church-ldm"
    kind = ddim.PixelBackbone if pixel else ldm.LatentBackbone
    if name in ("church-ldm", "ffhq-ldm", "bedroom-ldm"):
        kind = compvis.CompVis
    source = object.__new__(kind)
    source.kl = kl
    source.scale = 0.5 if kl else 1.0
    width = 4 if kl else 3
    source.net = UNet(width)
    source.dtype = torch.float32
    source.device = torch.device("cpu")
    source.alpha = torch.linspace(0.999, 0.4, 1000)
    source.scheduler = SimpleNamespace(
        init_noise_sigma=1.0, final_alpha_cumprod=torch.tensor(1.0)
    )
    source.initial = lambda seed: torch.full((1, width, 16, 16), 0.2)
    if not pixel:
        source.decoder = Decoder((512, 512, 256, 128) if kl else (512, 256, 128))
    return source


@pytest.fixture
def build(monkeypatch):
    pixel = diffusion_source("celeba-ddim")
    monkeypatch.setattr(ddim, "PixelBackbone", lambda *args: pixel)
    old = ldm.native_for
    monkeypatch.setattr(
        ldm,
        "native_for",
        lambda root, n, device: old(root, n, device)
        if root.name.endswith("-dit")
        else diffusion_source(root.name),
    )
    monkeypatch.setattr(flow, "_load", lambda root: (Transformer(), Decoder((8, 8, 8, 8))))

    def create(name, state=None, **kwargs):
        return grids.engines(name.split("-")[-1], name, "cpu", state, **kwargs)

    return create


def test_refuse_foreign_weights_before_loading_backbone():
    state = dict(family="ddim", dataset="celeba")
    for model, name in (
        ("ddim", "church-ddim"),
        ("ddim", "ffhq-ddim"),
        ("ldm", "celeba-ldm"),
        ("dit", "celeba-ddim"),
    ):
        with pytest.raises(ValueError):
            grids.engines(model, name, "cpu", state)


@pytest.mark.parametrize("name", [f"{dataset}-{model}" for dataset, model in PUBLIC])
def test_single_policy_and_restore(build, name):
    views = build(name)
    assert tuple(views) == GRIDS
    base = views[100]
    for n, view in views.items():
        assert view.native.net is base.native.net
        assert view.model is base.model
        assert all(
            a is b
            for a, b in zip(view.policy.parameters(), base.policy.parameters(), strict=True)
        )
        if name.endswith("-dit"):
            assert view.native.embeddings.shape == (n, 256)
            assert float(view.policy.grid_info[0, 1]) == pytest.approx(math.log(0.5 / n) / 5)
        assert view.policy.grid_info.shape == (n, 3)
        assert torch.isfinite(view.policy.grid_info).all()
        assert torch.isfinite(view.policy.spans).all()
        assert view.policy.grid_times.tolist() == list(view.native.times)
        if view.policy.latent:
            assert view.native.decoder is base.native.decoder
    with torch.no_grad():
        base.model.head.adjust.weight.add_(0.1)
        base.policy.router.geometry.weight.add_(0.2)
    state = dict(policy=base.policy.state_dict(), model=base.model.state_dict())
    assert {"grid_times", "spans", "grid_info"}.isdisjoint(state["policy"])
    assert all(not k.startswith(("net.", "decoder.")) for k in state["model"])
    for n in set(TEST) - set(GRIDS):
        with pytest.raises(ValueError):
            build(name, state, grids=(n,))
    restored = build(name, state, grids=(125, 275, 375, 500), testing=True)
    assert restored[125].model is restored[500].model
    torch.testing.assert_close(restored[500].policy.state_dict(), state["policy"])
    torch.testing.assert_close(restored[500].model.state_dict(), state["model"])
    with pytest.raises(ValueError):
        base.policy.check_grid(restored[500].native)


@pytest.mark.parametrize(
    "name", ["celeba-ddim", "celeba-ldm", "church-ldm", "ffhq-ldm", "bedroom-dit"]
)
def test_sample_replay_and_gradients(build, name):
    view = build(name, grids=(150,))[150]
    native, model = view.native, view.model
    x = native.initial(42)
    policy = view.policy
    policy.router.requires_grad_(True)
    clean = torch.full_like(x, 2.5)
    step = policy.step(clean, 0.5, 2281)
    assert step["control"].shape == (1, 41)
    torch.testing.assert_close(step["control"][0, -3:], native.grid_info[74])
    torch.testing.assert_close(step["control"][:, 29], step["stop_logit"])
    if policy.latent:
        torch.testing.assert_close(policy.hop_adjust(clean, clean, 0.5, 2281, 4), clean)
    step["route_logits"].sum().backward()
    for layer in (policy.router.geometry, policy.router.spans):
        assert layer.weight.grad.abs().sum() > 0
    policy.requires_grad_(False)
    for bad in (2047, 16385, 2345.0):
        with pytest.raises(ValueError):
            view.generate(42, bad, lambda *_: True)
    for cap in (2048, 2281, 16384):
        (image,), stats, frame = view.generate(42, cap, lambda *_: True, capture=True)
        assert 102 <= stats["pos"] < 150 and stats["calls"] <= stats["pos"]
        assert image.shape[1] == 3
        (replayed,) = view.replay(frame, 42, cap)
        torch.testing.assert_close(replayed, image)
        model.zero_grad(set_to_none=True)
        replayed.mean().backward()
        for tap in model.film:
            assert tap.layers[0].in_features == 7
            assert tap.layers[-1].bias.grad.abs().sum() > 0
        assert model.head.blocks[-1].expand.bias.grad.abs().sum() > 0
        if policy.latent:
            assert all(not b.resnets[-1]._forward_hooks for b in native.decoder.decoder.up_blocks)
        if not name.endswith("-dit"):
            assert not native.net.mid_block._forward_hooks
            assert not native.net.up_blocks[0]._forward_hooks
