# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Partition and integrity checks using only synthetic inputs."""

import io
import json
import unittest
from hashlib import md5, sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from badiff import data


class DataTest(unittest.TestCase):
    def test_face_splits(self):
        names = [
            f"train/train-{shard:05d}-of-00006-{row:05d}.png"
            for shard, row in (divmod(i, 4667) for i in range(27976))
        ]
        splits = data.face_splits(names)
        self.assertEqual(data.face_splits(names[::-1]), splits)
        train, reference = splits["train"], splits["reference"]
        self.assertEqual(
            (len(train), len(reference), len(set(train + reference))), (2048, 4096, 6144)
        )
        # The reference output order is part of the protocol.
        for rows, digest in [
            (train[:512], "c7aff2bc212701cd9fd9843edd87acbb9760d37cedc36b7b1c2aad79864d3156"),
            (reference, "0d30794724966efce3572aa128146f8fe4061e5cf32f88519ecf9a84f8db9e08"),
        ]:
            self.assertEqual(sha256("\n".join(rows).encode()).hexdigest(), digest)
        remaining = sorted(set(names) - set(reference) - set(train[:512]))
        added = np.random.default_rng(860971).choice(len(remaining), 1536, replace=False)
        self.assertEqual(train[512:], [remaining[i] for i in added])
        with self.assertRaises(ValueError):
            data.face_splits(names[:-1] + names[:1])

    @unittest.skipUnless(find_spec("pyarrow"), "needs the optional data dependencies")
    def test_face_inputs(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            for i in range(6):
                shard = source / f"train-{i:05d}-of-00006.parquet"
                image = Image.new("RGB", (256, 256), (i, 0, 2))
                payload = io.BytesIO()
                image.save(payload, format="PNG")
                pq.write_table(pa.table({"image": [{"bytes": payload.getvalue()}]}), shard)
            records = dict(data._faces(sorted(source.glob("*.parquet"))))
            self.assertEqual(len(records), 6)
            self.assertEqual(data._face(next(iter(records.values()))).size, (256, 256))
            with self.assertRaisesRegex(ValueError, "28,000 rows"):
                list(data._face_rows(source))

    def test_reference_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "splits.json"
            manifest.write_bytes(b"{}")
            with patch.dict(data.REFERENCE_DIGESTS, celeba=data._digest(b"{}")), patch.object(
                data, "verified_files"
            ) as verify:
                data.verify_reference(root, "celeba")
                self.assertEqual([item.args[2] for item in verify.call_args_list], ["train", "reference"])
                manifest.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Split checksum"):
                    data.verify_reference(root, "celeba")

    def test_ffhq_order(self):
        splits = data.ffhq_splits()
        expected = {
            "train": "5627bfe79c2526f7a35bfd147d9614aca29036c673cf41d0f283823da7ffff5b",
            "reference": "eb62c2c1b31fdcee46cf734235ba32aa91fae6154afe3c00b1b7b501b25eb7c9",
        }
        for split, ids in splits.items():
            self.assertEqual(data._digest(",".join(map(str, ids)).encode()), expected[split])

    def test_ffhq_pixels(self):
        with TemporaryDirectory() as tmp, patch.object(data, "COUNTS", dict(train=1, reference=1)):
            source = Path(tmp)
            output = source / "prepared"
            args = SimpleNamespace(dataset="ffhq", source=source, output=output)
            images = source / "images1024x1024"
            images.mkdir()
            pins = {}
            for j, ids in enumerate(data.ffhq_splits().values()):
                image = Image.new("RGB", (1024, 1024), (j, 44, 90))
                image.save(images / f"{ids[0]:05d}.png")
                pins[ids[0]] = md5(image.tobytes(), usedforsecurity=False).hexdigest()
            with patch.object(data, "_ffhq_metadata", return_value=pins):
                data.prepare_data(args)
                for split in data.COUNTS:
                    with Image.open(data.verified_files(output, "ffhq", split)[0]) as im:
                        self.assertEqual(im.size, (256, 256))
                with self.assertRaises(FileExistsError):
                    data.prepare_data(args)
                pins[next(iter(pins))] = "changed"
                args.output = source / "rejected"
                with self.assertRaisesRegex(ValueError, "pixel mismatch"):
                    data.prepare_data(args)
                self.assertFalse(args.output.exists())

    @unittest.skipUnless(find_spec("lmdb"), "needs the optional data dependencies")
    def test_lsun_extension_and_integrity(self):
        import lmdb

        # A small replica with a rejected crop before the reference block.
        for domain, (folder, _, _) in data.LSUN.items():
            with self.subTest(domain=domain), TemporaryDirectory() as tmp:
                source = Path(tmp)
                database = source / folder
                keys = {"church": "bcgadfeh", "bedroom": "degcfbha"}[domain]
                rows = []
                with lmdb.open(str(database)) as db, db.begin(write=True) as tx:
                    for draw, key in enumerate(keys):
                        # Draw 1 has different borders but the same center as draw 0.
                        image = Image.new("RGB", (260, 256), (max(0, draw - 1), 20, 30))
                        image.putpixel((0, 0), (0, 0, draw))
                        payload = io.BytesIO()
                        image.save(payload, format="PNG")
                        tx.put(key.encode(), payload.getvalue())
                        if draw != 1:
                            crop = image.crop((2, 0, 258, 256))
                            rows.append(
                                dict(
                                    id=key,
                                    draw=draw,
                                    width=260,
                                    height=256,
                                    sha256=data._digest(payload.getvalue()),
                                    pixel_sha256=data._digest(image.tobytes()),
                                    crop_sha256=data._digest(crop.tobytes()),
                                )
                            )
                pinned = data._digest(
                    "\n".join(
                        f"{r['id']}:{r['pixel_sha256']}:{r['crop_sha256']}" for r in rows[:3]
                    ).encode()
                )
                output = source / "prepared"
                args = SimpleNamespace(dataset=domain, source=source, output=output)
                with patch.object(data, "COUNTS", dict(train=3, reference=2)), patch.object(
                    data, "PREFIX_TRAIN", 1
                ), patch.dict(data.LSUN, {domain: (folder, len(keys), pinned)}):
                    data.prepare_data(args)
                    info = json.loads((output / "splits.json").read_text())
                    self.assertEqual(info["train"], [r["id"] for r in (rows[:1] + rows[3:5])])
                    self.assertEqual(info["reference"], [r["id"] for r in rows[1:3]])
                    data.verified_files(output, domain, "reference")
                    first = data.verified_files(output, domain, "train")[0]
                    first.write_bytes(b"damaged")
                    with self.assertRaisesRegex(ValueError, "Changed image"):
                        data.verified_files(output, domain, "train")
                    args.output = source / "rejected"
                    with patch.dict(data.LSUN, {domain: (folder, len(keys), "wrong")}):
                        with self.assertRaisesRegex(ValueError, "training selection"):
                            data.prepare_data(args)
                    self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
