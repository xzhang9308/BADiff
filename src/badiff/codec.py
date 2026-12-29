# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Direct JPEG XL. The same RGB source is used for every distance trial."""

import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from .common import ALLOWED


def chunk(name, payload):
    content = name + payload
    return struct.pack(">I", len(payload)) + content + struct.pack(">I", zlib.crc32(content))


def png(pixels):
    """8-bit, untagged, noninterlaced RGB with PNG filter 0 on every row."""
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise ValueError("Expected RGB bytes")
    h, w = pixels.shape[:2]
    if min(w, h) < 1:
        raise ValueError("Empty image")
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = np.zeros((h, 1 + w * 3), dtype=np.uint8)
    rows[:, 1:] = pixels.reshape(h, -1)
    return (
        bytes.fromhex("89504e470d0a1a0a")
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 0))
        + chunk(b"IEND", b"")
    )


def budget_boundary(size, cap):
    """Find the lowest observed positive distance that fits the actual file budget."""
    low, high = 0.01, 1.0
    if size(low) <= cap:
        return low
    while size(high) > cap:
        if high == 25:
            return None
        low, high = high, min(25.0, high * 2)
    for _ in range(9):
        mid = (low + high) / 2
        if size(mid) <= cap:
            high = mid
        else:
            low = mid
    return high


@dataclass
class Delivery:
    decoded: torch.Tensor | None
    packet: bytes
    attempts: int


def _run(*cmd):
    try:
        subprocess.run([*cmd, "--num_threads=0"], check=True, capture_output=True, timeout=120)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode(errors="replace")) from exc


def encode(raw, cap, *, required=True):
    """Encode, verify the byte limit and decode. Training uses a straight-through gradient."""
    if (
        type(cap) is not int
        or cap not in ALLOWED
        or raw.shape != (1, 3, 256, 256)
        or not raw.detach().abs().amax().item() <= 1.00001
    ):
        raise ValueError("Expected a supported cap and one RGB image in [-1, 1]")
    pixels = (
        ((raw.detach().clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    )
    with TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "source.png", Path(tmp) / "decoded.ppm"
        source.write_bytes(png(pixels))
        with Image.open(source) as check:
            if (
                check.mode != "RGB"
                or check.size != (256, 256)
                or check.tobytes() != pixels.tobytes()
            ):
                raise ValueError("JPEG XL input does not match the generated pixels")
        packets = {}

        def size(distance):
            if distance not in packets:
                stream = Path(tmp) / f"{len(packets)}.jxl"
                _run("cjxl", source, stream, "-d", str(distance), "-e", "5")
                length = stream.stat().st_size
                if not length:
                    raise ValueError("Empty JPEG XL packet")
                packets[distance] = stream, length
            return packets[distance][1]

        chosen = budget_boundary(size, cap)
        if chosen is None:
            if required:
                raise ValueError(f"No JPEG XL distance meets the {cap}-byte cap")
            return Delivery(None, b"", len(packets))
        stream, length = packets[chosen]
        if chosen != min(d for d, (_, n) in packets.items() if n <= cap):
            raise ValueError("Invalid JPEG XL distance selection")
        _run("djxl", stream, output)
        packet = stream.read_bytes()
        with Image.open(output) as image:
            if image.size != (256, 256) or len(packet) != length:
                raise ValueError("Unexpected JPEG XL output")
            frame = torch.from_numpy(np.array(image.convert("RGB"), copy=True)).to(raw.device)
        decoded = frame.permute(2, 0, 1)[None].float() / 127.5 - 1
        if raw.requires_grad:
            decoded = decoded + (raw - raw.detach())
        return Delivery(decoded, packet, len(packets))
