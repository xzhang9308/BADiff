# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""BADiff · Train, sample and evaluate budget-adaptive image generators."""

import argparse
import gc
import json
import os
from datetime import timedelta
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist

from . import RATES, __version__, ddim, ldm
from .common import CAPS, STEPS, digest, stage_seed
from .pretrain import check_pair, pretrain
from .protocol import DATASETS, MODELS, bind_run, codec_hashes, settings, verify_backbone
from .quality import COUNTS, score
from .stopping import decision
from .train import train, write_json


def restore(engine, args, device):
    root = args.checkpoint
    stop = json.loads((root / "stop.json").read_text())
    info = json.loads((root / "config.json").read_text())
    upstream = json.loads((root / "training.json").read_text())
    expected = dict(
        **upstream,
        training_manifest=digest(root / "training.json"),
        joint=digest(root / "joint.pt"),
        stop=digest(root / "stop.json"),
    )
    if (
        info != expected
        or info["model"] != args.model
        or info["dataset"] != args.dataset
        or info["steps"] != args.steps
        or tuple(info["caps"]) != CAPS
        or info["router"] != digest(args.router)
        or info["initial"] != digest(args.initial)
        or info["identity"] != args.identity
        or stop["identity"] != args.identity
        or stop["training_manifest"] != info["training_manifest"]
    ):
        raise ValueError("Weights and stop rule do not match this training run")
    engine.model.load_state_dict(
        torch.load(root / "joint.pt", weights_only=True, map_location="cpu")
    )
    engine.model.eval()
    return decision(stop["balanced"], engine.horizon, device)


def stage(args, name, fn, device):
    start = monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    print("Starting", name, flush=True)
    result = fn()
    torch.cuda.synchronize(device)
    elapsed = monotonic() - start
    report = dict(
        identity=args.identity,
        seconds=elapsed,
        process_hours=elapsed / 3600,
        max_reserved=torch.cuda.max_memory_reserved(device),
        max_allocated=torch.cuda.max_memory_allocated(device),
    )
    with (args.run / "stages.jsonl").open("a") as f:
        f.write(json.dumps(dict(stage=name, **report)) + "\n")
    print(name, report, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(args, device, world, rank):
    if args.command == "smoke":
        from .smoke import smoke

        codec_hashes()
        verify_backbone(args.backbone, args.dataset, args.model)
        smoke(args, device)
        return
    bind_run(args)
    if args.command == "start":
        from .smoke import smoke

        check = args.run / "smoke.json"
        if not check.exists():
            report = stage(args, "smoke", lambda: smoke(args, device), device)
            write_json(check, dict(identity=args.identity, **report))
        if json.loads(check.read_text())["identity"] != args.identity:
            raise ValueError("Smoke run mismatch")
        stage(args, "pretrain", lambda: pretrain(args, device), device)
    check_pair(args.identity, args.router, args.initial)
    seed = stage_seed(args.dataset, args.model, args.steps, "joint-weights")
    torch.manual_seed(seed)
    module = ddim if args.model == "ddim" else ldm
    engine = module.build(args.backbone, args.router, args.initial, args.steps, device, seed=seed)
    if args.command == "start":
        args.output = args.checkpoint
        return stage(args, "train", lambda: train(engine, args, device, world, rank), device)
    from .evaluate import evaluate

    decide = restore(engine, args, device)
    if args.command == "sample":
        sample(engine, decide, args)
    elif args.command == "quality":
        score(engine, decide, args, device)
    else:
        args.output = args.run / "eval.json"
        args.count = 2048
        evaluate(engine, decide, args, device, world, rank)


@torch.inference_mode()
def sample(engine, decide, args):
    from .codec import encode

    if args.output.exists():
        raise FileExistsError(args.output)
    cap = CAPS[RATES.index(args.bpp)]
    (image,), route, _ = engine.generate(args.seed, cap, decide)
    result = encode(image, cap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(result.packet)
    print(
        json.dumps(
            dict(file=str(args.output), seed=args.seed, cap=cap, bytes=len(result.packet), **route)
        )
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="badiff", description=__doc__)
    parser.add_argument("--version", action="version", version=f"BADiff {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print all supported recipes without using a GPU")
    for name, help_text in (
        ("smoke", "test a frozen backbone, gradients and JPEG XL without training"),
        ("start", "train all BADiff stages from a public backbone"),
        ("sample", "encode one image using a completed run"),
        ("quality", "compute paired FID without timing on one GPU"),
        ("evaluate", "measure FID and time on one or more exclusive GPUs"),
    ):
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("--model", choices=MODELS, required=True)
        sub.add_argument("--dataset", choices=DATASETS, required=True)
        sub.add_argument("--steps", type=int, choices=STEPS, required=True)
        sub.add_argument("--backbone", type=Path, help="default: assets/<dataset>-<model>")
        if name != "smoke":
            sub.add_argument("--run", type=Path, help="default: runs/<dataset>-<model><steps>")
        if name in {"start", "quality", "evaluate"}:
            sub.add_argument("--data", type=Path, help="default: data/<dataset>")
        if name in {"start", "evaluate"}:
            sub.add_argument("--resume", action="store_true", help="resume a matching run")
        if name == "quality":
            sub.add_argument(
                "--count",
                type=int,
                choices=COUNTS,
                default=2048,
                help="stop after this many paired requests (default: 2048)",
            )
        if name == "sample":
            sub.add_argument("--seed", type=int, default=19300000)
            sub.add_argument("--bpp", type=float, choices=RATES, required=True)
            sub.add_argument("--output", type=Path, required=True, help="new .jxl file")
    args = parser.parse_args(argv)
    if args.command == "list":
        return args
    if (args.dataset, args.model, args.steps) not in settings():
        parser.error("Unsupported recipe. See 'badiff list'.")
    group = f"{args.dataset}-{args.model}"
    args.backbone = args.backbone or Path("assets") / group
    args.run = getattr(args, "run", None) or Path("runs") / f"{group}{args.steps}"
    args.data = getattr(args, "data", None) or Path("data") / args.dataset
    if args.command == "sample" and args.output.suffix.lower() != ".jxl":
        parser.error("--output must be a .jxl file")
    return args


def main():
    args = parse_args()
    if args.command == "list":
        for dataset, model, steps in settings():
            print(f"--model {model} --dataset {dataset} --steps {steps}")
        return
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world < 1 or (args.command != "evaluate" and world != 1):
        raise SystemExit("Only evaluate supports multiple processes.")
    if not torch.cuda.is_available():
        raise SystemExit("BADiff needs a CUDA GPU with bfloat16 support.")
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This device lacks bfloat16 support.")
    if world == 1:
        return run(args, device, 1, 0)
    dist.init_process_group("gloo", timeout=timedelta(hours=48))
    try:
        run(args, device, world, dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
