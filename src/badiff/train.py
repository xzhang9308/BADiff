# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Five-rate BADiff fitting on a frozen backbone and trajectory controller."""

import json
import math

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from .codec import encode
from .common import CAPS, digest, stage_seed
from .metrics import encoder, real_features
from .stopping import PRICES, decision, fit_rule, observe

CALIBRATION = range(14700000, 14700768)
TRAIN = range(14900000, 14900512)


def projector(real, dimensions):
    """Estimate the whitening transform solely from the training images."""
    if real.ndim != 2 or not 0 < dimensions < min(real.shape) or not torch.isfinite(real).all():
        raise ValueError("Invalid training population")
    center = real.mean(0)
    _, singular, vectors = torch.linalg.svd((real - center).double(), full_matrices=False)
    if singular[dimensions - 1] < 1.0e-8:
        raise ValueError("Degenerate training basis")
    projection = (
        vectors[:dimensions].T * (math.sqrt(len(real) - 1) / singular[:dimensions])
    ).float()
    return center, projection


def population_distance(query, bank, index):
    """Whitened Gaussian W2 in the train-only semantic subspace against N(0,I)."""
    n = len(bank)
    # Only the freshly decoded row carries a gradient. Multiplication by n
    # scales this single-row update to the full-population objective.
    data = torch.cat([bank[:index], query[None], bank[index + 1 :]]).double()
    mean = data.mean(0)
    residual = data - mean
    covariance = residual.T @ residual / (n - 1)
    ev = torch.linalg.eigvalsh(covariance)
    distance = (mean.square() + (ev.clamp_min(1e-8).sqrt() - 1).square()).mean()
    return distance, n * distance


def rates(index, length):
    if not 0 <= index < length or length < 2:
        raise ValueError("Invalid training step")
    factor = 0.25 + 0.375 * (1 + math.cos(math.pi * index / (length - 1)))
    return 0.00025 * factor, 0.00003 * factor


def merge_grads(model):
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None for p in params):
        raise ValueError("Missing training gradients")
    flat = torch.cat([p.grad.flatten() for p in params]).cpu()
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, grad in zip(
        params, flat.to(params[0].device).split([p.numel() for p in params]), strict=True
    ):
        p.grad.copy_(grad.view_as(p))


@torch.no_grad()
def capture(engine, seed, decide, net):
    target = engine.teacher(seed)
    row = dict(seed=seed, rgb=target.cpu(), reference=net((target + 1) / 2)[0].flatten(1).cpu())
    if hasattr(engine, "teacher_native"):
        row["native"] = engine.teacher_native(seed).cpu()
    for cap in CAPS:
        images, _, frame = engine.generate(seed, cap, decide, capture=True)
        replayed = engine.replay(frame, seed, cap)
        torch.testing.assert_close(replayed, images, atol=1e-4, rtol=0.0)
        (raw,) = images
        decoded = encode(raw, cap).decoded
        row[cap] = dict(frame=frame, feature=net((decoded + 1) / 2)[0].flatten().cpu())
    return row


def update(engine, net, metric, row, slot, basis, optimizer, index):
    center, projection, banks = basis
    optimizer.zero_grad(set_to_none=True)
    for group, lr in zip(optimizer.param_groups, rates(index, len(TRAIN)), strict=True):
        group["lr"] = lr
    for cap, bank in banks.items():
        frame = row[cap]["frame"]
        # Only the intermediate LDM target is in latent space.
        mid = engine.mid_loss(frame, row["seed"], cap, row.get("native", row["rgb"]))
        (0.5 / len(CAPS) * mid).backward()
        (raw,) = engine.replay(frame, row["seed"], cap)
        decoded = encode(raw, cap).decoded
        embedding = net((decoded + 1) / 2)[0].flatten(1)
        projected = ((embedding - center) @ projection)[0]
        _, distance = population_distance(projected, bank, slot)
        semantic = 1 - F.cosine_similarity(embedding, row["reference"]).mean()
        similarity = metric(decoded, row["rgb"]).mean()
        fidelity = similarity + 0.5 * F.l1_loss(decoded, row["rgb"])
        loss = fidelity + 1.5 * semantic + 1.08 * distance
        (loss * (1 / len(CAPS))).backward()
        bank[slot] = projected.detach()
    if dist.is_initialized():
        merge_grads(engine.model)
    if index == 0:
        for block in [engine.model.head, *engine.model.film]:
            if not any(p.grad is not None and p.grad.abs().max() > 0 for p in block.parameters()):
                raise ValueError("Missing gradient in trainable block")
    norm = torch.nn.utils.clip_grad_norm_(engine.model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def _barrier():
    if dist.is_initialized():
        dist.barrier()


def stage_seeds(base, seed, dataset, model, steps):
    """Each stage reserves one disjoint 1,000-seed block per experiment."""
    from .protocol import teacher_seeds

    if base.step != 1 or not 1 <= len(base) <= 1000:
        raise ValueError("Expected between one and 1000 consecutive seeds")
    block = teacher_seeds(dataset, model, steps).start - 800000
    offset = block + seed % (1001 - len(base))
    return range(base.start + offset, base.stop + offset)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def bind(path, expected, resume):
    """A new directory is also valid on resume after a pre-stage interruption."""
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Run identity or inputs changed: {path}")
    else:
        write_json(path, expected)


def save_record(path, binding, value):
    """Publish the tensor last. A crash before rename leaves no completed record."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(value, tmp)
    write_json(path.with_suffix(".json"), dict(binding=binding, sha256=digest(tmp)))
    tmp.replace(path)


def load_record(path, binding, location="cpu"):
    info = json.loads(path.with_suffix(".json").read_text())
    if info["binding"] != binding or info["sha256"] != digest(path):
        raise ValueError(f"Record identity or checksum mismatch: {path}")
    return torch.load(path, weights_only=True, map_location=location)


def _collect(root, source, seeds, compute, world, rank, resume):
    """One writer per seed. Records are verified before fitting on every restart."""
    for i, seed in enumerate(seeds[rank::world], 1):
        path = root / f"{seed}.pt"
        if not (resume and path.exists()):
            save_record(path, dict(source=source, seed=seed), compute(seed))
            print(root.name, "rank", rank, i, seed, flush=True)
    _barrier()


def train(engine, args, device, world, rank):
    """Reuse verified captures after a crash, always restarting AdamW and its banks."""
    import lpips

    if engine.horizon != args.steps:
        raise ValueError("Training grid mismatch")

    def seed(name):
        return stage_seed(args.dataset, args.model, args.steps, name)

    root = args.output
    group = (args.dataset, args.model, args.steps)
    calibration = stage_seeds(CALIBRATION, seed("calibration"), *group)
    training = stage_seeds(TRAIN, seed("tails"), *group)
    order_seed = seed("joint-order")
    protocol = dict(
        identity=args.identity,
        dataset=args.dataset,
        model=args.model,
        steps=args.steps,
        caps=list(CAPS),
        router=digest(args.router),
        initial=digest(args.initial),
        calibration=[calibration.start, calibration.stop],
        training=[training.start, training.stop],
        order_seed=order_seed,
        real=2048,
        dimensions=16,
    )
    manifest = root / "training.json"
    config = root / "config.json"
    if rank == 0:
        root.mkdir(parents=True, exist_ok=args.resume)
        bind(manifest, protocol, args.resume)
        for folder in ("exits", "tails"):
            (root / folder).mkdir(exist_ok=args.resume)
    _barrier()
    if json.loads(manifest.read_text()) != protocol:
        raise ValueError("Inconsistent training inputs across ranks")
    source = digest(manifest)
    stop = root / "stop.json"
    weights = root / "joint.pt"

    def receipt():
        return dict(**protocol, training_manifest=source, joint=digest(weights), stop=digest(stop))

    if config.exists():
        if not args.resume or json.loads(config.read_text()) != receipt():
            raise ValueError("Mismatched completed training artifacts")
        return

    net = encoder(device)
    metric = lpips.LPIPS(net="squeeze").to(device).eval().requires_grad_(False)
    basis_path = root / "basis.pt"
    basis_key = dict(source=source, stage="basis")
    if rank == 0 and not (args.resume and basis_path.exists()):
        features = real_features(args.real, 2048, net, device)
        # Compute a single CPU SVD, avoiding rank-dependent choices of signs.
        save_record(basis_path, basis_key, projector(features.cpu(), 16))
    _barrier()
    center, projection = load_record(basis_path, basis_key)

    _collect(
        root / "exits",
        source,
        calibration,
        lambda s: observe(engine, s, net, metric),
        world,
        rank,
        args.resume,
    )
    if rank == 0:
        traces = (
            item
            for s in calibration
            for item in load_record(root / "exits" / f"{s}.pt", dict(source=source, seed=s))
        )
        rule = fit_rule(traces, PRICES, horizon=engine.horizon)
        bind(
            stop, dict(identity=args.identity, training_manifest=source, balanced=rule), args.resume
        )
    _barrier()
    saved = json.loads(stop.read_text())
    if saved["identity"] != args.identity or saved["training_manifest"] != source:
        raise ValueError("Mismatched stop rule")
    decide = decision(saved["balanced"], engine.horizon, device)
    tail_source = digest(stop)
    _collect(
        root / "tails",
        tail_source,
        training,
        lambda s: capture(engine, s, decide, net),
        world,
        rank,
        args.resume,
    )

    def load(slot, location):
        s = training[slot]
        row = load_record(root / "tails" / f"{s}.pt", dict(source=tail_source, seed=s), location)
        if row["seed"] != s or any(row[c]["frame"]["horizon"] != args.steps for c in CAPS):
            raise ValueError("Mismatched tail trajectory")
        return row

    # Only the small budget embeddings stay resident across steps.
    features = {cap: [] for cap in CAPS[rank::world]}
    for slot in range(len(training)):
        row = load(slot, "cpu")
        for cap in features:
            features[cap].append(row[cap]["feature"])
    banks = {
        cap: ((torch.stack(v) - center) @ projection).to(device) for cap, v in features.items()
    }
    basis = center.to(device), projection.to(device), banks
    optimizer = torch.optim.AdamW(
        [dict(params=engine.model.film.parameters()), dict(params=engine.model.head.parameters())]
    )
    order = np.random.default_rng(order_seed).permutation(len(training)).tolist()
    for index, slot in enumerate(order):
        norm = update(engine, net, metric, load(slot, device), slot, basis, optimizer, index)
        if rank == 0 and (index + 1) % 8 == 0:
            print("updates", index + 1, "of", len(order), "norm", norm, flush=True)
    _barrier()
    if rank == 0:
        tmp = weights.with_suffix(".pt.tmp")
        torch.save(engine.model.state_dict(), tmp)
        tmp.replace(weights)
        write_json(config, receipt())
    _barrier()
