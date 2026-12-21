# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Paired quality evaluation with no claims about latency on shared GPUs."""

from .common import CAPS, digest
from .evaluate import START, measure
from .metrics import FidReference, encoder, real_features
from .train import bind, load_record, save_record, write_json

COUNTS = (32, 128, 256, 512, 1024, 2048)


def summarize(samples, ref, caps):
    from .metrics import paired_fid

    def features(label):
        return {s: v[label].numpy() for s, (_, v) in samples.items() if label in v}

    rates = []
    for cap in caps:
        key = str(cap)
        row = paired_fid(
            ref,
            features("raw_" + key),
            features("native"),
            features("badiff_" + key),
            features("full_" + key),
        )
        row["target_bpp"] = cap / 8192
        for arm in ("badiff", "full"):
            sizes = [r[key][arm] for r, _ in samples.values() if r[key][arm]]
            if any(n < 0 or n > cap for n in sizes):
                raise ValueError("Delivery outside budget")
            row[arm] = dict(
                delivered=len(sizes), actual_bpp=sum(sizes) / len(sizes) / 8192 if sizes else None
            )
        rates.append(row)
    return rates


def score(engine, decide, args, device):
    """Resume from verified records and publish paired summaries at fixed sizes."""
    root = args.run / "quality"
    root.mkdir(exist_ok=True)
    record = root / "protocol.json"
    bind(
        record,
        dict(
            identity=args.identity,
            checkpoint=digest(args.checkpoint / "config.json"),
            start=START,
            caps=list(CAPS),
            mode="quality-only",
            reference=4096,
        ),
        True,
    )
    source = digest(record)
    net = encoder(device)
    ref = FidReference(real_features(args.reference, 4096, net, device))
    samples = {}
    for i in range(1, args.count + 1):
        seed = START + i - 1
        path = root / f"{seed}.pt"
        key = dict(source=source, seed=seed)
        if not path.exists():
            rows, vec = measure(engine, decide, net, seed, device)
            sizes = {k: {a: t["bytes"] for a, t in arms.items()} for k, arms in rows.items()}
            save_record(path, key, (sizes, vec))
        samples[seed] = load_record(path, key)
        if i in COUNTS:
            rates = summarize(samples, ref, CAPS)
            write_json(root / f"fid-{i}.json", dict(source=source, requests=i, rates=rates))
            print(args.run.name, i, [r["paired"]["delta"] for r in rates], flush=True)
