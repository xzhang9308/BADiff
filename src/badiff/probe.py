# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Measured JPEG XL supervision for the controller, used only during pretraining."""

import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .codec import budget_boundary


def _run(*command):
    proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{command[0]} failed: {proc.stderr}")
    return proc.stdout


def codec_sample(folder, pixels, seed, cap):
    """Return a measured visual byte length and, if the cap holds, decoded RGB.

    Train the controller on the first packet with Butteraugli <= 1. A rejected
    example still needs a size label, measured separately without the byte cap.
    """
    if pixels.shape != (256, 256, 3) or pixels.dtype != np.uint8 or cap <= 0:
        raise ValueError("Expected one 256x256 RGB byte image and a positive byte cap")
    with TemporaryDirectory(dir=folder, prefix=f"probe-{seed}-") as tmp:
        root = Path(tmp)
        source = root / "source.png"
        Image.fromarray(pixels).save(source, compress_level=1)
        packets, scores = {}, {}

        def size(distance):
            if distance not in packets:
                dest = root / f"{len(packets)}.jxl"
                _run("cjxl", source, dest, "-d", str(distance), "-e", "5", "--num_threads=1")
                n = dest.stat().st_size
                if n == 0:
                    raise ValueError("Empty JPEG XL stream")
                packets[distance] = dest, n
            return packets[distance][1]

        def score(distance):
            if distance not in scores:
                stream = packets[distance][0]
                out = stream.with_suffix(".png")
                _run("djxl", stream, out, "--num_threads=1")
                with Image.open(out) as image:
                    rgb = np.array(image.convert("RGB"), copy=True)
                if rgb.shape != pixels.shape:
                    raise ValueError("Incorrect decoded dimensions")
                # Compare RGB bytes without color metadata introduced by djxl.
                Image.fromarray(rgb).save(out, compress_level=1)
                report = _run("butteraugli_main", source, out)
                metric = float(report.strip().splitlines()[0])
                if not math.isfinite(metric) or metric < 0:
                    raise ValueError("Invalid Butteraugli score")
                scores[distance] = metric, rgb
            return scores[distance][0]

        def first(distances):
            return next((d for d in distances if size(d) <= cap and score(d) <= 1), None)

        grid = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
        chosen = first(grid)
        if chosen is None:
            boundary = budget_boundary(size, cap)
            if boundary is not None:
                nearby = {min(25.0, boundary * k) for k in (1, 1.02, 1.05, 1.10)}
                feasible = {d for d, (_, n) in packets.items() if n <= cap}
                chosen = first(sorted(feasible | nearby))
        if chosen is None:
            chosen = first((*reversed(grid), 0.25, 0.125, 0.0625, 0.01, 0.0))
        if chosen is not None:
            metric, decoded = scores[chosen]
            return (
                dict(
                    delivered=True,
                    visual_bytes=size(chosen),
                    length_source="delivered",
                    butteraugli=metric,
                ),
                decoded,
            )
        for distance in (1.5, 1.0, 0.5, 0.0):
            length = size(distance)
            if score(distance) <= 1:
                if length <= cap:
                    raise ValueError("Missed a valid visual packet")
                return (
                    dict(
                        delivered=False,
                        visual_bytes=length,
                        length_source="uncapped_visual_probe",
                        butteraugli=None,
                    ),
                    None,
                )
        raise ValueError("Lossless JPEG XL failed visual verification")
