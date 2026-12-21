# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""CPU checks for the independent native grids. No weights, images or codecs required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from badiff import bootstrap, ddim, ldm
from badiff.common import HOPS, STEPS, stage_seed, timesteps, valid_hops
from badiff.router import NativeTrajectoryModel, TrajectoryModel
from badiff.trajectory import PROGRESS, _noise_schedule, _observe_now


def _native(steps, latent):
    def advance(eps, t, state, eta=0):
        return SimpleNamespace(pred_original_sample=state, prev_sample=state)

    native = SimpleNamespace(
        horizon=steps,
        times=timesteps(steps, latent),
        alpha=torch.linspace(0.999, 0.4, 1000),
        initial=lambda seed: torch.full((1, 3, 16, 16), 0.1),
        scheduler=SimpleNamespace(step=advance),
    )
    if latent:
        native.epsilon = lambda x, t: x * 0.1
        native.transitions = {}
        a = native.alpha[list(native.times)]
        for h in HOPS:
            x, y = a[:-h], a[h:]
            native.transitions[h] = (
                y.sqrt() - ((1 - y) * x / (1 - x)).sqrt(),
                y.sqrt(),
                (1 - y).sqrt(),
            )
    else:
        native.step = lambda x, i: (x * 0.1, advance(None, i, x))
    return native


class GridTests(unittest.TestCase):
    def test_supervision_on_every_legal_path(self):
        # Merge paths with the same position and count. The next decision
        # depends only on those two values and the policy's chosen hop.
        for n in STEPS:
            counts = [set() for _ in range(n)]
            counts[0].add(0)
            for index in range(n - 1):
                for count in counts[index]:
                    for hop in valid_hops(index, n):
                        take = _observe_now(index + 1, n, hop, count)
                        self.assertLess(count + take, len(PROGRESS))
                        counts[index + hop].add(count + take)
            self.assertEqual(counts[-1], {len(PROGRESS) - 1})
            self.assertTrue(_observe_now(n, n, 0, len(PROGRESS) - 1))
        self.assertTrue(_observe_now(92, 100, 8, 5))

    def test_real_image_coverage(self):
        for n in STEPS:
            seed = stage_seed("church", "ddim", n, "router")
            rounds = _noise_schedule(2048, 768, seed)
            all_ids = []
            for batches in rounds:
                self.assertEqual(len(batches), 384)
                self.assertEqual({len(ids) for ids in batches}, {2, 3})
                part = np.concatenate(batches)
                self.assertEqual(len(set(part)), 1024)
                all_ids.extend(part)
            self.assertEqual(sorted(all_ids), list(range(2048)))

    def test_seeds_and_grid_identity(self):
        settings = (("celeba", "ddim"), ("bedroom", "ddim"), ("church", "ddim"), ("celeba", "ldm"))
        seeds = {
            stage_seed(dataset, model, n, stage)
            for dataset, model in settings
            for n in STEPS
            for stage in ("bootstrap", "router", "initialize", "joint-order")
        }
        self.assertEqual(len(seeds), 48)
        self.assertTrue(all(0 <= s < 2**31 for s in seeds))
        with self.assertRaises(ValueError):
            TrajectoryModel(400)
        with self.assertRaises(RuntimeError):
            TrajectoryModel(200).load_state_dict(TrajectoryModel(100).state_dict())
        with self.assertRaises(ValueError):
            NativeTrajectoryModel(100).check_grid(_native(100, False))

    def test_unknown_seed_requests(self):
        for request in (
            ("ffhq", "ddim", 100, "controller"),
            ("celeba", "unknown", 100, "controller"),
            ("unknown", "dit", 500, "controller"),
            ("ffhq", "ldm", 50, "controller"),
            ("celeba", "ddim", 100.0, "controller"),
            ("celeba", "ddim", 100, "unknown"),
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                stage_seed(*request)

    def test_teacher_cache_identity(self):
        native = _native(100, False)
        fixture = ({"full_rgb": torch.ones(3, 4, 4)}, [(17, 10240)], [(21, 22, 23)])
        with TemporaryDirectory() as tmp, patch.object(
            bootstrap, "_collect_seed", return_value=fixture
        ) as collect:
            cache = Path(tmp)
            for _ in range(2):
                bootstrap._collect(native, [17], "cpu", 5, cache)
            self.assertEqual(collect.call_count, 1)
            with self.assertRaises(ValueError):
                bootstrap._collect(native, [17], "cpu", 6, cache)
            with (cache / "17.pt").open("ab") as file:
                file.write(b"damaged")
            with self.assertRaises(ValueError):
                bootstrap._collect(native, [17], "cpu", 5, cache)

    def test_sparse_anchors(self):
        for latent in (False, True):
            for n in STEPS:
                native = _native(n, latent)
                stride = 1000 // n
                self.assertEqual(native.times[0], 1000 - stride if latent else 999)
                self.assertEqual(native.times[-1], 0 if latent else stride - 1)
                for cap in bootstrap.CAPS:
                    _, visits = bootstrap._trajectory(native, 71, cap)
                    fractions = [p for p, _ in visits]
                    self.assertEqual(len(fractions), len(bootstrap.ANCHORS))
                    self.assertEqual(sorted(set(fractions)), fractions)
                    self.assertEqual(fractions[-1], 1.0)

    def test_hops_calibration_and_replay(self):
        for n in STEPS:
            for latent, cls, sampler in (
                (False, TrajectoryModel, ddim.DDIM),
                (True, NativeTrajectoryModel, ldm.LDM),
            ):
                native, policy = _native(n, latent), cls(n)
                out = policy.step(native.initial(0), 0.5, 10240, calls=n // 2)
                self.assertEqual("image" in out, not latent)
                self.assertEqual(float(out["control"][0, 25]), 0.5)
                self._exercise(native, policy, sampler)
                if n == 500:
                    self._exercise(native, policy, sampler, dense=True)

    @torch.no_grad()
    def _exercise(self, native, policy, sampler, dense=False):
        def step(x, *args):
            return dict(
                corrected=x,
                thumbnail=None,
                route_logits=x.new_tensor([[3, 2, 1, 0] if dense else [0, 1, 2, 3]]),
                control=x.new_zeros(1, 38),
            )

        def predict(native, state, *args):
            return state * 0.1, state

        head = (lambda native, x, *args: x) if policy.latent else (lambda x, *args: x)
        engine = sampler(
            native, policy, SimpleNamespace(head=head, raw_step=predict, predict=predict)
        )
        with patch.object(policy, "step", step), patch.object(
            policy.adapter, "predict", lambda x, *args: x
        ), patch.object(policy, "hop_adjust", side_effect=lambda x, *args: x) as adjust:
            images, stats, frame = engine.generate(2, 10240, lambda *args: False, capture=True)
            self.assertEqual(stats["pos"], native.horizon)
            hops = [call.args[-1] for call in adjust.call_args_list]
            self.assertEqual(sum(hops), native.horizon - 1)
            self.assertTrue(set(hops).issubset(HOPS))
            torch.testing.assert_close(engine.replay(frame, 2, 10240), images)
            positions = [visit["pos"] for visit in engine.exit_trace(2, 10240)]
            self.assertGreaterEqual(positions[0], 0.68 * native.horizon)
            self.assertEqual(positions[-1], native.horizon)
            if dense:
                self.assertEqual(positions, list(range(340, 501)))
                self.assertEqual(frame["mid_index"], 299)
                self.assertIsNotNone(frame["mid_state"])


if __name__ == "__main__":
    unittest.main()
