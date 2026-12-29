# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Progressive paired quality evaluation on one or more shared GPUs."""

from .evaluate import collect

COUNTS = (32, 128, 256, 512, 1024, 2048)


def run(args, engine, rule, device):
    """Reuse completed seeds and report every requested milestone without timing."""
    if args.count not in COUNTS:
        raise ValueError(f"Expected a sample count in {COUNTS}")
    milestones = tuple(n for n in COUNTS if n <= args.count)
    collect(args, engine, rule, device, milestones, timing=False)
