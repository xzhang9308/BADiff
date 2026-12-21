# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Exercise interruption, integrity checks and paired evaluation on CPU."""

import json
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from torch import nn

from badiff import evaluate, initialize, train
from badiff.common import CAPS, STEPS, stage_seed
from badiff.protocol import PUBLIC, teacher_seeds


class _Engine:
    horizon = 100

    def __init__(self):
        self.model = nn.Module()
        self.model.head = nn.Linear(1, 1, bias=False)
        self.model.film = nn.ModuleList([nn.Linear(1, 1, bias=False)])
        for p in self.model.parameters():
            nn.init.constant_(p, 0.2)

    def teacher(self, seed):
        return torch.full((1, 1), (seed % 53) / 100)

    def mid_loss(self, frame, seed, cap, target):
        return (self.model.film[0](target) - 0.5).square().mean()

    def replay(self, frame, seed, cap):
        return (self.model.head(self.model.film[0](self.teacher(seed) + cap / 1e5)),)

    def generate(self, seed, cap, decide, capture=False):
        return self.replay(None, seed, cap), dict(calls=13), dict(horizon=self.horizon)


class _Metric(nn.Module):
    def forward(self, x, y):
        return (x - y).abs()


def _trace(engine, seed, net, metric):
    return [
        (
            [
                dict(pos=p, calls=p, control=[v] * 38, encodes=1, size=cap, lpips=v, semantic=0.0)
                for p, v in ((76, 1.0), (84, 0.0), (100, 0.1))
            ],
            cap,
        )
        for cap in CAPS
    ]


def _inputs(stack, root):
    stack.enter_context(pytest.MonkeyPatch.context()).setitem(
        sys.modules, "lpips", NS(LPIPS=lambda net: _Metric())
    )
    stack.enter_context(patch.object(train, "CALIBRATION", range(14700000, 14700004)))
    stack.enter_context(patch.object(train, "TRAIN", range(14900000, 14900004)))
    stack.enter_context(patch.object(train, "observe", _trace))

    def features(path, count, net, device):
        return torch.randn(24, 2048, generator=torch.Generator().manual_seed(count))

    for mod in train, evaluate:
        stack.enter_context(
            patch.object(mod, "encoder", lambda device: lambda x: (x.repeat(1, 2048),))
        )
        stack.enter_context(patch.object(mod, "real_features", features))
        stack.enter_context(
            patch.object(
                mod, "encode", lambda x, cap, **kw: NS(decoded=x, packet=b"rgb", attempts=1)
            )
        )
    return NS(
        identity="1" * 64,
        model="ddim",
        dataset="celeba",
        steps=100,
        router=root / "router",
        initial=root / "initial",
        real=root,
        resume=False,
        output=root / "train",
        checkpoint=root / "train",
        reference=root,
        count=8,
    )


class IsolationTest(unittest.TestCase):
    def test_experiment_seeds(self):
        seen = set(range(evaluate.START, evaluate.START + 2048))
        for dataset, model in PUBLIC:
            for steps in STEPS:
                group = dataset, model, steps
                teachers = teacher_seeds(*group)
                self.assertTrue(seen.isdisjoint(teachers))
                seen.update(teachers)
                for base, stage, length in (
                    (initialize.SEEDS, "initialize-trajectories", 64),
                    (train.CALIBRATION, "calibration", 768),
                    (train.TRAIN, "tails", 512),
                ):
                    batch = train.stage_seeds(base, stage_seed(*group, stage), *group)
                    self.assertEqual(len(batch), length)
                    self.assertTrue(seen.isdisjoint(batch))
                    seen.update(batch)

    def test_discard_and_retry_whole_seed_on_gpu_contention(self):
        device = torch.device("cuda:2")
        with ExitStack() as stack:
            stack.enter_context(
                patch.dict(evaluate.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"})
            )
            stack.enter_context(patch.object(evaluate.os, "getpid", return_value=10))
            both, own = "10\n22\n", "10\n"
            query = stack.enter_context(
                patch.object(
                    evaluate.subprocess,
                    "check_output",
                    side_effect=[both, own, both, own, own, "22\n"],
                )
            )
            pause = stack.enter_context(patch.object(evaluate, "sleep"))
            run = stack.enter_context(
                patch.object(evaluate, "measure", side_effect=[({}, "busy"), ({}, "clean")])
            )
            times, sample = evaluate._isolated_measure(None, None, None, 7, device)
            self.assertEqual((times["discarded"], sample), (1, "clean"))
            self.assertEqual(run.call_count, 2)
            self.assertEqual(pause.call_count, 2)
            self.assertEqual(query.call_args.args[0][2], "2")
            with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                evaluate._other_processes(device)


class ResumeTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.args = _inputs(stack, self.root)
        self.args.initial.write_bytes(b"start")
        self.args.router.write_bytes(b"policy")
        self.device = torch.device("cpu")

    def test_joint_restart(self):
        args = self.args
        with patch.object(train, "update", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                train.train(_Engine(), args, self.device, 1, 0)
        self.assertFalse((args.output / "config.json").exists())
        self.assertEqual(len(list((args.output / "tails").glob("*.pt"))), 4)
        args.resume = True
        with patch.object(train, "observe", side_effect=AssertionError), patch.object(
            train, "capture", side_effect=AssertionError
        ):
            train.train(_Engine(), args, self.device, 1, 0)
        saved = torch.load(args.output / "joint.pt", weights_only=True)
        self.assertTrue(all(torch.isfinite(t).all() for t in saved.values()))
        self.assertFalse(torch.equal(saved["head.weight"], _Engine().model.head.weight))
        train.train(_Engine(), args, self.device, 1, 0)
        args.identity = "2" * 64
        with self.assertRaisesRegex(ValueError, "identity"):
            train.train(_Engine(), args, self.device, 1, 0)

    def test_swapped_record(self):
        path = self.root / "one.pt"
        train.save_record(path, {"seed": 1}, torch.ones(1))
        with self.assertRaisesRegex(ValueError, "identity"):
            train.load_record(path, {"seed": 2})
        path.write_bytes(b"wrong content")
        with self.assertRaisesRegex(ValueError, "checksum"):
            train.load_record(path, {"seed": 1})

    def test_evaluation_restart(self):
        args = self.args
        args.checkpoint.mkdir()
        (args.checkpoint / "config.json").write_text(json.dumps({"identity": args.identity}))
        args.output = self.root / "evaluation.json"
        measure = evaluate.measure

        def interrupt(engine, decide, net, seed, device):
            if seed == evaluate.START + 3:
                raise InterruptedError
            return measure(engine, decide, net, seed, device)

        with patch.object(evaluate, "measure", interrupt), self.assertRaises(InterruptedError):
            evaluate.evaluate(_Engine(), None, args, self.device, 1, 0)
        self.assertFalse(args.output.exists())
        args.resume = True
        with patch.object(evaluate, "measure", wraps=measure) as measured:
            evaluate.evaluate(_Engine(), None, args, self.device, 1, 0)
            self.assertEqual(measured.call_count, 1 + args.count - 3)
        results = json.loads(args.output.read_text())
        self.assertEqual(len(results["rates"]), 5)
        for rate in results["rates"]:
            self.assertEqual(rate["paired"]["n"], args.count)
            self.assertEqual(rate["arms"]["full"]["calls"], args.steps)
        self.assertEqual(len(list(args.output.with_suffix(".samples").glob("*.pt"))), args.count)


if __name__ == "__main__":
    unittest.main()
