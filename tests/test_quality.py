# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Verify paired quality reports independently of training and timing."""

import unittest
import torch
from badiff import quality
from badiff.common import CAPS
from badiff.metrics import FidReference


class QualityTest(unittest.TestCase):
    def setUp(self):
        x = torch.randn(20, 2048, generator=torch.Generator().manual_seed(5))
        self.ref = FidReference(x)
        self.samples = {}
        for i, v in enumerate(x):
            sizes = {str(c): {"badiff": c, "full": c} for c in CAPS}
            vectors = {"native": v}
            for c in CAPS:
                for label in ("raw_", "badiff_", "full_"):
                    vectors[label + str(c)] = v
            self.samples[i] = (sizes, vectors)

    def test_pairing_and_units(self):
        cap = str(CAPS[0])
        for i, arm in enumerate(("badiff", "full")):
            sizes, vectors = self.samples[i]
            sizes[cap][arm] = 0
            del vectors[arm + "_" + cap]
        rates = quality.summarize(self.samples, self.ref, CAPS)
        self.assertEqual(rates[0]["paired"]["n"], 18)
        self.assertEqual(rates[0]["raw"]["n"], 20)
        self.assertEqual(rates[0]["badiff"]["delivered"], 19)
        for row in rates:
            self.assertEqual(row["paired"]["delta"], 0)
            self.assertEqual(row["target_bpp"], row["badiff"]["actual_bpp"])
            self.assertNotIn("speedup", row)

    def test_sign(self):
        cap = CAPS[0]
        for _, vectors in self.samples.values():
            vectors["full_" + str(cap)] = vectors["native"] + 0.25
        row = quality.summarize(self.samples, self.ref, [cap])[0]
        self.assertAlmostEqual(row["paired"]["delta"], -128.0, places=3)

    def test_oversize(self):
        self.samples[1][0][str(CAPS[0])]["full"] += 1
        with self.assertRaises(ValueError):
            quality.summarize(self.samples, self.ref, [CAPS[0]])
