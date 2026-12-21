# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""CPU interface checks with synthetic tensors. No downloads or GPU required."""

import json
import sys
import unittest
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from badiff import bootstrap, ddim, initialize, ldm, pretrain, train, trajectory
from badiff.common import CAPS, HOPS


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NS(block_out_channels=(3, 8, 16))
        self.mid_block = nn.Identity()
        self.up_blocks = nn.ModuleList([nn.Identity(), nn.Identity()])

    def forward(self, x):
        hidden = self.mid_block(x.mean(1, keepdim=True).expand(-1, 16, -1, -1))
        return x * 0.02 + 0.1 * self.up_blocks[-2](hidden[:, :8]).mean(1, keepdim=True)


class _Grid:
    def __init__(self, latent):
        self.latent = latent
        self.alpha = torch.linspace(0.999, 0.5, 1000)

    def set_timesteps(self, n):
        self.stride = 1000 // n
        self.timesteps = torch.arange(1000 - self.stride if self.latent else 999, -1, -self.stride)

    def step(self, eps, t, state, eta):
        a = self.alpha[t]
        b = self.alpha[max(t - self.stride, 0)]
        clean = (state - (1 - a).sqrt() * eps) / a.sqrt()
        return NS(pred_original_sample=clean, prev_sample=b.sqrt() * clean + (1 - b).sqrt() * eps)


class _Pixel:
    def __init__(self, root, steps, device):
        self.device = device
        self.net = _Net()
        self.horizon = steps
        self.scheduler = _Grid(isinstance(self, _Latent))
        self.scheduler.set_timesteps(steps)
        self.times = self.scheduler.timesteps.tolist()
        self.alpha = self.scheduler.alpha

    def initial(self, seed):
        return torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(seed)) * 0.12

    def step(self, state, index):
        eps = self.net(state)
        return eps, self.scheduler.step(eps, self.times[index], state, eta=0)


class _Latent(_Pixel):
    def __init__(self, root, steps, device):
        super().__init__(root, steps, device)
        self.transitions = {}
        for hop in HOPS:
            a, b = self.alpha[self.times[:-hop]], self.alpha[self.times[hop:]]
            self.transitions[hop] = (
                b.sqrt() - ((1 - b) * a / (1 - a)).sqrt(),
                b.sqrt(),
                (1 - b).sqrt(),
            )
        blocks = [NS(resnets=[nn.Identity()]) for _ in range(3)]
        self.decoder = NS(decoder=NS(up_blocks=blocks))

    def epsilon(self, x, t):
        return self.net(x)

    def encode(self, x):
        return x

    def decode(self, x):
        base = F.avg_pool2d(x, 4)
        for block, c in zip(self.decoder.decoder.up_blocks, (512, 256, 128)):
            base = block.resnets[-1](base.mean(1, keepdim=True).expand(-1, c, -1, -1))
        return F.interpolate(base[:, :3], size=(16, 16)).clamp(-1, 1)


class _Metric(nn.Module):
    def __init__(self, net):
        super().__init__()

    def forward(self, x, y):
        return (x - y).abs().mean()


class _Features(nn.Module):
    def forward(self, x):
        return (F.avg_pool2d(x, 4).flatten(1).repeat(1, 43)[:, :2048],)


def _probe(folder, pixels, seed, cap):
    return dict(delivered=True, visual_bytes=cap - 1), pixels.copy()


def _encode(x, cap):
    return NS(decoded=x, packet=bytes(cap - 1))


class PretrainTest(unittest.TestCase):
    def test_both_models(self):
        with ExitStack() as ctx:
            threads = torch.get_num_threads()
            ctx.callback(torch.set_num_threads, threads)
            torch.set_num_threads(1)
            ctx.enter_context(torch.random.fork_rng(devices=[]))
            torch.manual_seed(13)
            real = torch.randn(2048, 2048)
            reference = (list(range(4)), real.mean(0), torch.randn(2048, 12) / 64)
            ctx.enter_context(pytest.MonkeyPatch.context()).setitem(
                sys.modules, "lpips", NS(LPIPS=_Metric)
            )
            for mod in (pretrain, initialize, trajectory):
                ctx.enter_context(patch.object(mod, "encoder", lambda device: _Features()))
            for mod in (bootstrap, initialize, train):
                ctx.enter_context(patch.object(mod, "encode", _encode))
            for mod in (bootstrap, trajectory):
                ctx.enter_context(patch.object(mod, "codec_sample", _probe))
            for mod, name, value in [
                (ddim, "PixelBackbone", _Pixel),
                (ldm, "LatentBackbone", _Latent),
                (pretrain, "teacher_seeds", lambda *args: range(4)),
                (pretrain, "real_features", lambda *args: real),
                (pretrain, "bootstrap", partial(bootstrap.bootstrap, updates=3)),
                (bootstrap, "_fixed_bytes", lambda pixels: int(pixels.mean()) * 80),
                (trajectory, "_reference", lambda *args: reference),
                (trajectory, "_read", lambda path: torch.full((3, 16, 16), 128, dtype=torch.uint8)),
                (
                    pretrain,
                    "train_router",
                    partial(trajectory.train_router, updates=3, round_size=2),
                ),
                (initialize, "SEEDS", range(3)),
            ]:
                ctx.enter_context(patch.object(mod, name, value))
            for name, builder in (("ddim", ddim), ("ldm", ldm)):
                with self.subTest(name=name), TemporaryDirectory() as tmp:
                    self._exercise(name, builder, Path(tmp), real)

    def _exercise(self, name, builder, root, real):
        device = torch.device("cpu")
        out = root / name
        args = NS(
            model=name,
            dataset="celeba",
            steps=100,
            data=root,
            backbone=root,
            run=out,
            router=out / "model.pt",
            initial=out / "initial.pt",
            files=list(range(4)),
            identity=name + "100",
            resume=False,
        )
        with patch.object(pretrain, "initialize", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                pretrain.pretrain(args, device)
        args.resume = True
        with patch.object(pretrain, "bootstrap", side_effect=AssertionError), patch.object(
            pretrain, "train_router", side_effect=AssertionError
        ):
            pretrain.pretrain(args, device)
        router, initial = out / "model.pt", out / "initial.pt"
        pretrain.check_pair(args.identity, router, initial)
        with self.assertRaisesRegex(ValueError, "same pretraining run"):
            pretrain.check_pair(name + "200", router, initial)
        receipt = (out / "pretrain.json").read_text()
        self.assertEqual(
            set(json.loads(receipt)["completed"]), {"warmup.pt", "model.pt", "initial.pt"}
        )
        pretrain.pretrain(args, device)
        self.assertEqual(receipt, (out / "pretrain.json").read_text())
        state = torch.load(initial, weights_only=True)
        policy = torch.load(router, weights_only=True)
        self.assertTrue(all(torch.isfinite(t).all() for t in [*state.values(), *policy.values()]))
        for key in (
            "film.0.layers.2.weight",
            "film.1.layers.2.weight",
            "head.blocks.0.expand.weight",
        ):
            self.assertGreater(state[key].abs().max().item(), 0.0)
        for key in (
            "stop.2.weight",
            "router.residual.2.weight",
            "adapter.hop_conditioner.delta.weight",
        ):
            self.assertGreater(policy[key].abs().max().item(), 0.0)
        for steps in (args.steps,):
            engine = builder.build(root, router, initial, steps, device)
            for key, value in engine.model.state_dict().items():
                if name == "ddim" or key.startswith("film."):
                    torch.testing.assert_close(value, state[key], atol=0, rtol=0)
            self.assertFalse(any(p.requires_grad for p in engine.policy.parameters()))
            # Use the actual five-budget capture, replay and gradient update.
            net = _Features()
            row = train.capture(engine, 31, lambda *args: True, net)
            center, basis = train.projector(real, 16)
            banks = {cap: torch.randn(4, 16) for cap in CAPS}
            opt = torch.optim.AdamW(
                [
                    dict(params=engine.model.film.parameters()),
                    dict(params=engine.model.head.parameters()),
                ]
            )
            norm = train.update(
                engine, net, _Metric("squeeze"), row, 0, (center, basis, banks), opt, 0
            )
            self.assertTrue(np.isfinite(norm))
        with router.open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "same pretraining run"):
            pretrain.check_pair(args.identity, router, initial)
        with self.assertRaisesRegex(ValueError, "Changed pretraining artifact"):
            pretrain.pretrain(args, device)


if __name__ == "__main__":
    unittest.main()
