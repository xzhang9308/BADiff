# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Bound CPU-only codec work and retain the original device's decode arithmetic."""
import os
import torch

from .codec import Delivery, encode


def workers():
    count = int(os.environ.get("BADIFF_CODEC_WORKERS", "6"))
    if not 1 <= count <= 8:
        raise ValueError("Expected one to eight CPU workers per GPU")
    return count


def encode_cpu(raw, cap, *, required=True):
    if raw.device.type != "cpu" or raw.requires_grad:
        raise ValueError("Only detached CPU images may enter the codec queue")
    return encode(raw, cap, required=required)


def on_device(delivery, device):
    decoded = delivery.decoded
    if decoded is None or torch.device(device) == decoded.device:
        return delivery
    # Reconstruct the exact 8-bit frame that encode moves onto the GPU.
    pixels = ((decoded + 1) * 127.5).round().byte()
    frame = pixels[0].permute(1, 2, 0).contiguous().to(device)
    out = frame.permute(2, 0, 1)[None].float() / 127.5 - 1
    return Delivery(out, delivery.packet, delivery.attempts)


def cpu_input(raw):
    """Round on the original device exactly as encode before handing off."""
    if raw.device.type == "cpu":
        return raw.detach().clone()
    if not raw.detach().abs().amax().item() <= 1.00001:
        raise ValueError("Expected RGB values in [-1, 1]")
    pixels = ((raw.detach().clamp(-1, 1) + 1) * 127.5).round().byte()
    return pixels.cpu().float() / 127.5 - 1
