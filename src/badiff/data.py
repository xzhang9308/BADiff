# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Prepare 2,048 same-domain training images and 4,096 disjoint FID references."""

import argparse
import io
import json
from hashlib import md5, sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from .partitions import CELEBA_REFERENCE_ORDER, CELEBA_STRIDE, FFHQ_REFERENCE, FFHQ_TRAIN, LSUN_SHUFFLE

REFERENCE_DIGESTS = {
    "celeba": "ec7debcfcfd4f29f433b99cf89690ef9e0ff7b2adb2bec23994cc31c90eb38b5",
    "church": "42c4d21f2897e8dd044173e959a77a9a45ae52e91367cb73e05fd05778f4b388",
    "bedroom": "243e75e7a13691bd4c01304dd843177c218e8f6ecef4aafef40519d14480d0a2",
    "ffhq": "1e3eaafce189efd15799a0a6575f7d2f5dcccedc98125814e68092439d3bcab8",
}

COUNTS = {"train": 2048, "reference": 4096}
PREFIX_TRAIN = 512
FACE_SELECTION = "1713bc99d23d5d9def5ff78fa365307871a062e13ea67fe18ddb03f16678e21c"
# Complete LMDB directory, number of source keys and digest of the ordered
# (ID, original RGB, cropped RGB) tuples for train[:512] followed by reference.
LSUN = {
    "church": (
        "church_outdoor_train_lmdb",
        126227,
        "b701e6bfe5d918831e4b23bf4287a2919a79a8a802e5daa2fd2792636756e5d0",
    ),
    "bedroom": (
        "bedroom_train_lmdb",
        3033042,
        "c3ef2f1c525380a22c923dfb548987da7e512411016b141ca9fd154f1d9c40e9",
    ),
}


def _digest(data):
    return sha256(data).hexdigest()


def face_splits(names):
    """Reserve a fixed reference set and draw two non-overlapping training blocks."""
    names = sorted(names)
    if len(names) != 27976 or len(set(names)) != len(names):
        raise ValueError("Expected 27,976 unique CelebA-HQ training images")
    excluded = set(np.random.default_rng(286003).choice(len(names), 512, replace=False))
    eligible = {name for i, name in enumerate(names) if i not in excluded}
    reference = []
    for slot in CELEBA_REFERENCE_ORDER:
        shard, row = divmod(slot, CELEBA_STRIDE)
        name = f"train/train-{shard:05d}-of-00006-{row:05d}.png"
        if name in eligible:
            reference.append(name)
            if len(reference) == COUNTS["reference"]:
                break
    if len(reference) != COUNTS["reference"]:
        raise ValueError("Unexpected CelebA-HQ shard layout")
    reserved = set(reference)
    available = [name for name in names if name not in reserved]
    first = np.random.default_rng(120826).choice(len(available), 512, replace=False)
    train = [available[i] for i in first]
    reserved.update(train)
    remaining = [name for name in names if name not in reserved]
    second = np.random.default_rng(860971).choice(len(remaining), 1536, replace=False)
    return dict(train=train + [remaining[i] for i in second], reference=reference)


def verify_faces(pixels):
    """Verify the release selection against the sorted paths and decoded RGB values."""
    content = "\n".join(f"{name}:{pixels[name]}" for name in sorted(pixels))
    if sha256(content.encode()).hexdigest() != (
        "41f591049ad08b5d9855d97cee23f3ecfb9ae4a61037e1f20a81d03813d5c9e5"
    ):
        raise ValueError("Unexpected CelebA-HQ training paths or pixel hashes")


def _faces(shards):
    import pyarrow.parquet as pq

    for shard in shards:
        index = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["image"]):
            for row in batch.column(0).to_pylist():
                yield f"train/{shard.stem}-{index:05d}.png", row["bytes"]
                index += 1


def _face(record):
    from PIL import Image

    with Image.open(io.BytesIO(record)) as image:
        if image.size != (256, 256):
            raise ValueError("Incorrect CelebA-HQ resolution")
        return image.convert("RGB")


def _face_rows(source):
    shards = sorted(source.rglob("train-*.parquet"))
    if [s.name for s in shards] != [f"train-{i:05d}-of-00006.parquet" for i in range(6)]:
        raise ValueError("Expected the six CelebA-HQ training shards")
    # The first decoded occurrence owns a repeated pixel hash.
    unique = {}
    total = 0
    for name, record in _faces(shards):
        total += 1
        unique.setdefault(_digest(_face(record).tobytes()), name)
    if total != 28000:
        raise ValueError("Expected 28,000 rows before pixel deduplication")
    pixels = {name: digest for digest, name in unique.items()}
    verify_faces(pixels)

    selected = {
        name: (split, index)
        for split, names in face_splits(pixels).items()
        for index, name in enumerate(names)
    }
    for name, record in _faces(shards):
        if name not in selected:
            continue
        image = _face(record)
        digest = _digest(image.tobytes())
        if pixels[name] != digest:
            raise ValueError(f"Changed CelebA-HQ pixels for {name}")
        split, index = selected.pop(name)
        yield split, index, name, digest, digest, image
    if selected:
        raise ValueError("Incomplete CelebA-HQ selection")


def _lsun_rows(source, dataset):
    import lmdb
    from PIL import Image
    from torchvision.transforms import functional as tf

    name, entries, _ = LSUN[dataset]
    database = source if (source / "data.mdb").is_file() else source / name
    if not (database / "data.mdb").is_file():
        raise FileNotFoundError(database / "data.mdb")
    rng = Random(0)
    rng.setstate((3, (*LSUN_SHUFFLE[dataset], 624), None))
    raw, cropped = set(), set()
    with lmdb.open(
        str(database), readonly=True, lock=False, readahead=False
    ) as db, db.begin() as tx:
        if tx.stat()["entries"] != entries:
            raise ValueError(f"Expected the complete {dataset} training LMDB")
        keys = list(tx.cursor().iternext(values=False))
        if len(keys) != entries:
            raise ValueError("Incomplete LMDB key inventory")
        rng.shuffle(keys)
        for key in keys:
            payload = tx.get(key)
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    if min(image.size) < 256:
                        continue
                    rgb = image.convert("RGB")
                resized = tf.resize(rgb, 256, interpolation=tf.InterpolationMode.BILINEAR)
                crop = tf.center_crop(resized, [256, 256])
            except OSError:
                continue
            before = _digest(rgb.tobytes())
            after = _digest(crop.tobytes())
            if before in raw or after in cropped:
                continue
            identity = key.decode("utf8")
            rank = len(raw)
            raw.add(before)
            cropped.add(after)
            # The reference block sits between the two training blocks.
            if rank < PREFIX_TRAIN:
                split, index = "train", rank
            elif rank < PREFIX_TRAIN + COUNTS["reference"]:
                split, index = "reference", rank - PREFIX_TRAIN
            else:
                split, index = "train", rank - COUNTS["reference"]
            yield split, index, identity, before, after, crop
            if len(raw) == sum(COUNTS.values()):
                return
    raise ValueError(f"Too few distinct LSUN {dataset} images")


def ffhq_splits():
    return dict(
        train=list(FFHQ_TRAIN[: COUNTS["train"]]),
        reference=list(FFHQ_REFERENCE[: COUNTS["reference"]]),
    )


def _ffhq_metadata(path, chosen):
    """Decode one metadata record at a time to avoid keeping all landmarks."""
    raw = path.read_bytes()
    if _digest(raw) != "a3d1e8a76c82a4affca83b61132479ef5d1f22795d8a13477e5fd7c8d85123dd":
        raise ValueError("Unexpected ffhq-dataset-v1.json checksum")
    doc = raw.decode("utf-8")
    del raw
    decoder = json.JSONDecoder()
    cursor = 1
    selected = {}
    for _ in range(70000):
        while doc[cursor] in " \t\r\n,":
            cursor += 1
        key, cursor = decoder.raw_decode(doc, cursor)
        cursor = doc.index(":", cursor) + 1
        while doc[cursor].isspace():
            cursor += 1
        record, cursor = decoder.raw_decode(doc, cursor)
        index = int(key)
        if index in chosen:
            image = record["image"]
            category = "training" if index < 60000 else "validation"
            if (
                record["category"] != category
                or image["pixel_size"] != [1024, 1024]
                or Path(image["file_path"]).name != f"{index:05d}.png"
            ):
                raise ValueError(f"Unexpected FFHQ metadata for {index}")
            selected[index] = image["pixel_md5"]
    if set(selected) != chosen:
        raise ValueError("Missing FFHQ metadata")
    return selected


def _ffhq_rows(source):
    from PIL import Image

    splits = ffhq_splits()
    pins = _ffhq_metadata(
        source / "ffhq-dataset-v1.json", set(splits["train"] + splits["reference"])
    )
    images = {}
    for path in source.rglob("*.png"):
        if len(path.stem) != 5 or not path.stem.isdecimal():
            continue
        index = int(path.stem)
        if index in pins:
            if index in images:
                raise ValueError(f"Duplicate FFHQ image ID {index}")
            images[index] = path
    for split, ids in splits.items():
        for rank, index in enumerate(ids):
            if index not in images:
                raise FileNotFoundError(f"Missing FFHQ image {index:05d}.png under {source}")
            with Image.open(images[index]) as image:
                if image.format != "PNG" or image.size != (1024, 1024):
                    raise ValueError(f"Expected original 1024 px PNG at {images[index]}")
                rgb = image.convert("RGB")
            pixels = rgb.tobytes()
            if md5(pixels, usedforsecurity=False).hexdigest() != pins[index]:
                raise ValueError(f"FFHQ pixel mismatch for {index}")
            crop = rgb.resize((256, 256), Image.Resampling.LANCZOS)
            yield split, rank, index, _digest(pixels), _digest(crop.tobytes()), crop


def _validate(info, dataset):
    if dataset not in REFERENCE_DIGESTS or info["dataset"] != dataset:
        raise ValueError("Data domain mismatch")
    for group in (info, info["pixel_sha256"], info["crop_sha256"], info["sha256"]):
        if any(len(group[s]) != count for s, count in COUNTS.items()):
            raise ValueError("Incorrect split size")
        values = group["train"] + group["reference"]
        if any(v is None or v == "" for v in values) or len(set(values)) != len(values):
            raise ValueError("Empty or duplicate IDs, source pixels, cropped pixels or files")

    if dataset == "ffhq":
        if any(info[key] != ids for key, ids in ffhq_splits().items()):
            raise ValueError("Changed FFHQ selection")
        return

    def ordered(group):
        train = group["train"][:PREFIX_TRAIN] if dataset in LSUN else group["train"]
        return train + group["reference"]

    fields = [ordered(info), ordered(info["pixel_sha256"])]
    expected = FACE_SELECTION
    if dataset in LSUN:
        fields.append(ordered(info["crop_sha256"]))
        expected = LSUN[dataset][2]
    elif info["pixel_sha256"] != info["crop_sha256"]:
        raise ValueError("Unexpected crop of a 256px face image")
    rows = zip(*fields, strict=True)
    if _digest("\n".join(":".join(row) for row in rows).encode()) != expected:
        raise ValueError(f"Changed {dataset} training selection or FID reference")


def verified_files(root, dataset, split):
    """Check split identity and verify the files of the requested partition only."""
    root = Path(root)
    info = json.loads((root / "splits.json").read_text())
    _validate(info, dataset)
    paths = [root / split / f"{i:05d}.png" for i in range(COUNTS[split])]
    if paths != sorted((root / split).glob("*.png")):
        raise ValueError(f"Unexpected PNG inventory in {root / split}")
    for path, digest in zip(paths, info["sha256"][split], strict=True):
        if _digest(path.read_bytes()) != digest:
            raise ValueError(f"Changed image at {path}")
    return paths


def prepare_data(args):
    source = Path(args.source)
    if not source.is_dir():
        raise FileNotFoundError(source)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def empty():
        return {split: [None] * count for split, count in COUNTS.items()}

    info = dict(
        dataset=args.dataset, **empty(), pixel_sha256=empty(), crop_sha256=empty(), sha256=empty()
    )
    if args.dataset == "celeba":
        rows = _face_rows(source)
    elif args.dataset == "ffhq":
        rows = _ffhq_rows(source)
    else:
        rows = _lsun_rows(source, args.dataset)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        root = Path(tmp)
        for split in COUNTS:
            (root / split).mkdir()
        for split, index, identity, before, after, image in rows:
            path = root / split / f"{index:05d}.png"
            image.save(path, compress_level=1)
            info[split][index] = identity
            info["pixel_sha256"][split][index] = before
            info["crop_sha256"][split][index] = after
            info["sha256"][split][index] = _digest(path.read_bytes())
        _validate(info, args.dataset)
        manifest = json.dumps(info, indent=2, sort_keys=args.dataset == "ffhq") + "\n"
        (root / "splits.json").write_text(manifest)
        root.rename(output)
    print(args.dataset, COUNTS, _digest((output / "splits.json").read_bytes()), flush=True)


def verify_reference(root, dataset):
    """Check the complete reference split and the PNG payloads on disk."""
    root = Path(root)
    if _digest((root / "splits.json").read_bytes()) != REFERENCE_DIGESTS[dataset]:
        raise ValueError("Split checksum differs from the reference. See DATA.md for details.")
    for split in COUNTS:
        verified_files(root, dataset, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(REFERENCE_DIGESTS), required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source", type=Path, help="Prepare a new split from this directory")
    action.add_argument("--verify", action="store_true", help="Check a prepared reference split")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.verify:
        verify_reference(args.output, args.dataset)
        print(args.dataset, "verified", REFERENCE_DIGESTS[args.dataset])
    else:
        prepare_data(args)
