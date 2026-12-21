# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Negative tests for mixed backbones, identity receipts, weights and rules."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from badiff import protocol
from badiff.__main__ import restore
from badiff.common import CAPS, digest, stage_seed
from badiff.train import write_json


class ProtocolTest(unittest.TestCase):
    def test_backbone_and_unique_initialization(self):
        seeds = {
            stage_seed(ds, model, n, "controller")
            for ds, model, n in protocol.settings()
        }
        self.assertEqual(len(protocol.EXTENDED), 7)
        self.assertEqual(len(seeds), 33)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "diffusion_pytorch_model.bin").write_bytes(b"old")
            with self.assertRaises(ValueError):
                protocol.verify_backbone(root, "celeba", "ddim")

    def test_identity_cross_loads(self):
        with TemporaryDirectory() as tmp, patch.object(
            protocol, "verified_files", return_value=[]
        ), patch.object(
            protocol,
            "describe",
            return_value={"id": "celeba-ddim100", "controller_seed": 1, "teacher_seeds": [1, 129]},
        ):
            root = Path(tmp)
            args = SimpleNamespace(
                dataset="celeba",
                model="ddim",
                steps=100,
                run=root / "celeba-ddim100",
                data=root / "celeba",
                command="start",
                resume=False,
            )
            protocol.bind_run(args)
            with self.assertRaises(FileExistsError):
                protocol.bind_run(args)
            args.resume = True
            protocol.bind_run(args)
            for bad in ("celeba-ldm100", "church-ddim100", "celeba-ddim200"):
                write_json(args.run / "identity.json", dict(id=bad))
                with self.assertRaises(ValueError):
                    protocol.bind_run(args)

    def test_changed_stop_and_joint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                identity="x",
                model="ddim",
                dataset="church",
                steps=200,
                router=root / "model.pt",
                initial=root / "initial.pt",
                checkpoint=root,
            )
            for path in (args.router, args.initial, root / "joint.pt"):
                path.write_bytes(b"test")
            protocol_info = dict(
                identity="x",
                model="ddim",
                dataset="church",
                steps=200,
                router=digest(args.router),
                initial=digest(args.initial),
                caps=list(CAPS),
            )
            write_json(root / "training.json", protocol_info)
            source = digest(root / "training.json")
            write_json(root / "stop.json", dict(identity="x", training_manifest=source))
            write_json(
                root / "config.json",
                dict(
                    **protocol_info,
                    training_manifest=source,
                    joint=digest(root / "joint.pt"),
                    stop=digest(root / "stop.json"),
                ),
            )
            for name in ("joint.pt", "model.pt", "initial.pt", "stop.json"):
                path = root / name
                original = path.read_bytes()
                path.write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    restore(None, args, "cpu")
                path.write_bytes(original)
