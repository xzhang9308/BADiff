# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Train one BADiff model across sampling steps and bitrates, then sample or evaluate."""

import argparse
import json
import os
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
import torch.distributed as dist

from . import __version__, codec, shared
from .common import ALLOWED, TEST
from .protocol import DATASETS, MODELS, bind_run, codec_hashes, settings, verify_backbone
from .quality import COUNTS


def byte_budget(text):
    """Round a decimal bpp limit down to an integer number of bytes at 256 × 256."""
    try:
        rate = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Expected a decimal bitrate") from None
    if not rate.is_finite() or not Decimal("0.25") <= rate <= 2:
        raise argparse.ArgumentTypeError("Expected a bitrate between 0.25 and 2.0 bpp")
    numerator, denominator = rate.as_integer_ratio()
    return (numerator * 8192) // denominator


@torch.inference_mode()
def sample(engine, decide, args):
    if args.output.exists():
        raise FileExistsError(args.output)
    (image,), route, _ = engine.generate(args.seed, args.cap, decide)
    result = codec.encode(image, args.cap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(result.packet)
    print(
        json.dumps(
            dict(
                file=str(args.output),
                seed=args.seed,
                cap=args.cap,
                bytes=len(result.packet),
                **route,
            )
        )
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="badiff", description=__doc__)
    parser.add_argument("--version", action="version", version=f"BADiff {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print all model and dataset pairs without using a GPU")
    for name, help_text in (
        ("smoke", "test a frozen backbone, replay, gradients and JPEG XL without training"),
        ("start", "train one shared policy on seven step counts and continuous rate budgets"),
        ("sample", "generate a JPEG XL file using a trained policy"),
        ("quality", "measure paired FID and denoising calls without timing"),
        ("evaluate", "measure FID and speed on exclusive GPUs"),
    ):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("--model", choices=MODELS, required=True)
        sub.add_argument("--dataset", choices=DATASETS, required=True)
        if name != "start":
            sub.add_argument("--steps", type=int, choices=sorted(TEST), required=True)
        sub.add_argument("--backbone", type=Path, help="default: assets/<dataset>-<model>")
        if name != "smoke":
            sub.add_argument("--run", type=Path, help="default: runs/<dataset>-<model>")
        if name in {"start", "quality", "evaluate"}:
            sub.add_argument("--data", type=Path, help="default: data/<dataset>")
        if name in {"start", "evaluate"}:
            sub.add_argument("--resume", action="store_true", help="resume a matching run")
        if name == "quality":
            sub.add_argument("--count", type=int, choices=COUNTS, default=2048)
        if name == "sample":
            sub.add_argument("--seed", type=int, default=19300000)
            sub.add_argument(
                "--bpp",
                type=byte_budget,
                dest="cap",
                metavar="BPP",
                required=True,
                help="target bitrate in [0.25, 2.0]",
            )
            sub.add_argument("--output", type=Path, required=True, help="new .jxl file")
    args = parser.parse_args(argv)
    if args.command == "list":
        return args
    if (args.dataset, args.model) not in settings():
        parser.error("Unsupported model and dataset. See 'badiff list'.")
    group = f"{args.dataset}-{args.model}"
    args.backbone = args.backbone or Path("assets") / group
    args.run = getattr(args, "run", None) or Path("runs") / group
    args.data = getattr(args, "data", None) or Path("data") / args.dataset
    if args.command == "sample":
        if args.output.suffix.lower() != ".jxl":
            parser.error("--output must be a .jxl file")
        if args.cap not in ALLOWED:
            parser.error("Unsupported byte budget")
    return args


@contextmanager
def training_lock(args, rank):
    """Prevent two independent training jobs from writing the same run."""
    if rank != 0:
        yield
        return
    import fcntl

    with (args.run / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Training is already running in {args.run}") from None
        yield


def run(args, device, world, rank):
    from . import pipeline

    if args.command == "smoke":
        from .smoke import smoke

        codec_hashes()
        verify_backbone(args.backbone, args.dataset, args.model)
        return smoke(args, device)
    if args.command == "start":
        shared.configure(args, device, world, rank)
        bind_run(args, world, rank)
        with training_lock(args, rank):
            shared.barrier()
            pipeline.start()
            shared.barrier()
        return

    shared.configure(args, device)
    bind_run(args, world, rank)
    engine, rule = pipeline.restore(args.steps)
    if args.command == "sample":
        return sample(engine, rule, args)
    if args.command == "quality":
        from .quality import run as evaluate
    else:
        from .evaluate import run as evaluate
    args.checkpoint.mkdir(parents=True, exist_ok=True)
    return evaluate(args, engine, rule, device)


def main():
    args = parse_args()
    if args.command == "list":
        for dataset, model in settings():
            print(f"--model {model} --dataset {dataset}")
        return
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world < 1 or (world != 1 and args.command in {"sample", "smoke"}):
        raise SystemExit("Use one process for smoke tests and sampling.")
    if args.command == "start" and world not in (1, 2, 4):
        raise SystemExit("Use one, two or four workers for joint training.")
    if not torch.cuda.is_available():
        raise SystemExit("BADiff needs a CUDA GPU with bfloat16 support.")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This device lacks bfloat16 support.")
    if world == 1:
        return run(args, device, 1, 0)
    backend = "nccl" if args.command == "start" else "gloo"
    dist.init_process_group(backend, timeout=timedelta(hours=48))
    try:
        run(args, device, world, dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
