# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""CPU checks for the shared controller on native grids. No weights, images or codecs required."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from badiff import bootstrap, ddim, grids, ldm
from badiff.common import GRIDS, HOPS, STEPS, TEST, timesteps, valid_hops
from badiff.router import NativeTrajectoryModel, TrajectoryModel
from badiff.trajectory import PROGRESS, _observe_now


def _native(steps, latent):
    def advance(eps, t, state, eta=0):
        return SimpleNamespace(pred_original_sample=state, prev_sample=state)

    native = SimpleNamespace(
        device=torch.device("cpu"),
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
    native.grid_info, native.spans = grids.geometry(native)
    return native


class GridTests(unittest.TestCase):
    def test_supervision_on_every_legal_path(self):
        # Merge paths with the same position and count. The next decision
        # depends only on those two values and the policy's chosen hop.
        for n in GRIDS:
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

    def test_training_and_evaluation_grids(self):
        self.assertEqual(GRIDS, tuple(range(100, 401, 50)))
        self.assertEqual(set(TEST) - set(GRIDS), {125, 275, 375, 500})
        for family in ("ddim", "ldm", "dit"):
            for n in TEST:
                times = grids.grid_times(family, n)
                self.assertEqual(len(times), n)
                self.assertTrue(all(i > j for i, j in zip(times, times[1:])))
                if n in STEPS:
                    stride = 1000 // n
                    first = 999 if family == "ddim" else 1000 - stride
                    self.assertEqual(times, tuple(range(first, -1, -stride)))
            for n in (50, 100.0, 1000):
                with self.assertRaises(ValueError):
                    grids.grid_times(family, n)
        with self.assertRaises(ValueError):
            grids.grid_times("unknown", 100)

    def test_exact_successor_and_terminal_time(self):
        alpha = torch.linspace(0.9985, 0.0001, 1000)
        for latent in (False, True):
            final = alpha[0] if latent else torch.tensor(1.0)
            source = SimpleNamespace(
                alpha=alpha,
                device=alpha.device,
                scheduler=SimpleNamespace(init_noise_sigma=1.0, final_alpha_cumprod=final),
            )
            for n in TEST:
                native = grids._view(source, "ldm" if latent else "ddim", n)
                a = alpha[list(native.times)]
                b = torch.cat((a[1:], final[None]))
                clean = torch.tensor(3.0 if latent else 0.15)
                noise = torch.tensor(-0.18)
                states = a.sqrt() * clean + (1 - a).sqrt() * noise
                for i in (0, 1, n // 2, n - 2, n - 1):
                    result = native.scheduler.step(noise, native.times[i], states[i])
                    torch.testing.assert_close(result.pred_original_sample, clean)
                    expected = b[i].sqrt() * clean + (1 - b[i]).sqrt() * noise
                    torch.testing.assert_close(result.prev_sample, expected)
                if latent:
                    for h in HOPS:
                        scale, signal, sigma = native.transitions[h]
                        torch.testing.assert_close(signal * clean + sigma * noise, states[h:])
                        torch.testing.assert_close(
                            scale, signal - sigma * (a[:-h] / (1 - a[:-h])).sqrt()
                        )
                else:
                    result = native.scheduler.step(
                        torch.tensor(0.0), native.times[-1], torch.tensor(3.0)
                    )
                    torch.testing.assert_close(result.pred_original_sample, torch.tensor(1.0))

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
                native = _native(n, latent)
                policy = cls(native)
                out = policy.step(native.initial(0), 0.5, 10240, calls=n // 2)
                self.assertEqual("image" in out, not latent)
                self.assertEqual(out["control"].shape, (1, 41))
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
                control=x.new_zeros(1, 41),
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
