# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Two on-policy fits for a single controller over seven sampling grids."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from . import bootstrap, shared as run, trajectory as tr
from .codec import encode
from .common import GRIDS, STAGE
from .data import verified_files
from .parallel_codec import encode_cpu, workers
from .shared import (
    barrier,
    budgets,
    engines,
    horizon,
    networks,
    present,
    read,
    round_seeds,
    save,
    shard,
    sync_grads,
)
from .train import population_distance

CHANNELS = 7
UPDATES_PER_GRID = 384


def _probe(raw, cap):
    # The byte predictor needs an uncensored label even when no packet fits.
    fixed = bootstrap._fixed_bytes(raw.permute(1, 2, 0).numpy())
    delivery = encode_cpu(tr._unit(raw, "cpu"), cap, required=False)
    return fixed, delivery.decoded


class Trainer(tr._Trainer):
    """Reuse the feature extractors across grid views of the same policy."""

    def __init__(self, view, pool=None, limit=0):
        super().__init__(run.FAMILY, view.native, view.policy, run.DEVICE, *networks())
        self.pool, self.limit = pool, limit
        self.pending = deque()

    def select(self, view):
        self.native, self.policy = view.native, view.policy

    def _score(self, raw, result, target, target_feature):
        length, decoded = result
        packet = dict(raw=raw, visual_bytes=length, delivered=decoded is not None)
        if decoded is not None:
            x = decoded.to(self.device)
            packet["lpips"] = float(self.metric(x, target).mean())
            packet["semantic"] = float(
                1 - F.cosine_similarity(tr._embedding(self.net, x), target_feature).mean()
            )
        return packet

    def _finish_one(self):
        # Score on the training thread in visit and hop order.
        packet, raw, future, target, feature = self.pending.popleft()
        packet.update(self._score(raw, future.result(), target, feature))

    def _measure(self, images, cap, target, target_feature):
        # The trajectory stores packet references without inspecting them until
        # _label. Probes only read CPU byte tensors and perform no GPU operations.
        if self.pool is None or self.limit < 1:
            raise ValueError("Collecting labels requires an active JPEG XL worker pool")
        packets = {}
        for hop, raw in images.items():
            if len(self.pending) >= self.limit:
                self._finish_one()
            future = self.pool.submit(_probe, raw, cap)
            packets[hop] = {}
            self.pending.append((packets[hop], raw, future, target, target_feature))
        # Every nonterminal visit has a legal 1-step branch. The terminal visit
        # contains only action 0 and must populate all packets before _label.
        if len(images) == 1:
            while self.pending:
                self._finish_one()
        return packets

    def semantic(self, image, target, bank, i, center, projection, cap):
        packet = encode(image, cap, required=False)
        if packet.decoded is None:
            # No substitute feature or bank entry for failed deliveries.
            self.policy.rate.requires_grad_(False)
            try:
                return tr._pressure(tr._log_bytes(self.policy.rate, image), cap), False
            finally:
                self.policy.rate.requires_grad_(True)
        feature = tr._embedding(self.net, packet.decoded)
        fidelity = (1 - F.cosine_similarity(feature, target)).mean()
        projected = ((feature - center) @ projection)[0]
        _, population = population_distance(projected, bank, i)
        bank[i] = projected.detach()
        return 1.5 * fidelity + 0.075 * population, True


def _setup(r, pool=None, limit=0):
    views = engines(read("warm" if r == 1 else "route1"))
    return views, Trainer(views[GRIDS[0]], pool, limit)


def _key(r, seed, channel):
    return f"labels{r}/{seed}-{channel}"


def _target(teacher, cap):
    full = teacher["full_rgb"]
    delivery = encode(tr._unit(full, run.DEVICE), cap, required=False)
    # When the teacher packet failed, only its full RGB target contributes.
    capped = tr._pixels(delivery.decoded) if delivery.decoded is not None else full
    pair = dict(full_rgb=full, budgets={cap: capped})
    if run.LATENT:
        pair["full_native"] = teacher["full_native"]
    return pair, delivery.decoded is None


def collect(r):
    count = workers()
    with ThreadPoolExecutor(max_workers=count) as pool:
        views, trainer = _setup(r, pool, 2 * count)
        _collect(r, views, trainer)
    barrier()


def _collect(r, views, trainer):
    for seed in shard(round_seeds(r)):
        n = horizon(seed)
        trainer.select(views[n])
        teacher = read(f"teachers/{seed}", mmap=True)["pair"]
        for channel, cap in enumerate(budgets(seed)):
            key = _key(r, seed, channel)
            if present(key):
                continue
            pair, failed = _target(teacher, cap)
            samples = trainer.collect(seed, cap, pair)
            failures = sum(
                not p["delivered"]
                for row in samples
                for p in (row["packet"], *(b["packet"] for b in row["branches"].values()))
            )
            save(
                key,
                dict(
                    steps=n,
                    seed=seed,
                    cap=cap,
                    pair=pair,
                    samples=samples,
                    teacher_failed=failed,
                    failures=failures,
                ),
            )
        print("Controller labels", r, run.rank, n, seed, flush=True)


def _load(r, seeds, channels):
    # Each rank owns complete population banks for its rate bands and maps
    # only those bands' labels. Keep RGB and dense residuals off the GPU.
    data = {}
    for c in channels:
        entries = []
        for seed in seeds:
            item = read(_key(r, seed, c), mmap=True)
            if (item["seed"], item["steps"], item["cap"]) != (
                seed,
                horizon(seed),
                budgets(seed)[c],
            ):
                raise ValueError("Unexpected grid, seed or byte budget in route labels")
            entries.append(item)
        data[c] = entries
        print(
            "Label failures",
            r,
            c,
            "teacher",
            sum(x["teacher_failed"] for x in entries),
            "candidate",
            sum(x["failures"] for x in entries),
            flush=True,
        )
    return data


def _schedule(r):
    rng = np.random.default_rng([STAGE, 391, r])
    for visit in range(UPDATES_PER_GRID):
        for n in rng.permutation(GRIDS):
            yield int(n), visit


def _noise_batches(r, count):
    # One disjoint half per round, assigned across global optimizer updates.
    if count != 2048:
        raise ValueError("Expected the 2,048-image training split")
    ids = np.random.default_rng(STAGE).permutation(count).reshape(2, -1)[r - 1]
    slots = len(range(0, UPDATES_PER_GRID * len(GRIDS), 4))
    return np.array_split(ids, slots)


def _optimizer(policy):
    policy.requires_grad_(True)
    policy.adapter.delivery.requires_grad_(False)
    params = [
        dict(params=[p for p in getattr(policy, name).parameters() if p.requires_grad], lr=lr)
        for name, lr in tr.RATES.items()
    ]
    if {id(p) for g in params for p in g["params"]} != {
        id(p) for p in policy.parameters() if p.requires_grad
    }:
        raise ValueError("Missing shared controller optimizer group")
    return torch.optim.AdamW(params, weight_decay=0.001)


def fit(r):
    if present(f"route{r}"):
        return
    views, trainer = _setup(r)
    seeds = tuple(round_seeds(r))
    groups = {n: [i for i, s in enumerate(seeds) if horizon(s) == n] for n in GRIDS}
    if any(len(g) != 24 for g in groups.values()) or not 1 <= run.world <= CHANNELS:
        raise ValueError("Incorrect controller batch configuration")
    channels = range(run.rank, CHANNELS, run.world)
    rows = _load(r, seeds, channels)
    files = verified_files(run.DATA, run.DATASET, "train")
    _, center, projection = tr._reference(trainer.net, files, run.DEVICE)
    batches = _noise_batches(r, len(files))
    with torch.no_grad():
        targets = torch.cat(
            [
                tr._embedding(trainer.net, tr._unit(row["pair"]["full_rgb"], run.DEVICE))
                for row in rows[channels[0]]
            ]
        )
    banks = {c: ((targets - center) @ projection).clone() for c in channels}
    policy = views[GRIDS[0]].policy
    opt = _optimizer(policy)
    failed = {c: 0 for c in channels}
    for step, (n, visit) in enumerate(_schedule(r)):
        trainer.select(views[n])
        opt.zero_grad(set_to_none=True)
        for c in channels:
            j, k = tr._visit(len(groups[n]), visit, r, c, STAGE + n)
            i = groups[n][j]
            row = rows[c][i]
            cap = row["cap"]
            rng = np.random.default_rng([STAGE, r, step, c])
            loss, image = trainer._loss(cap, row["pair"], row["samples"][k], rng)
            if step % 3 == 0:
                extra, delivered = trainer.semantic(
                    image, targets[i : i + 1], banks[c], i, center, projection, cap
                )
                failed[c] += int(not delivered)
                loss = loss + extra
            # sync_grads averages ranks. Scale locally for a global 1/7 per band.
            (loss * (run.world / CHANNELS)).backward()
            if step % 4 == 0:
                batch = batches[step // 4]
                for offset, index in enumerate(batch):
                    if (step // 4 + 3 * offset + r) % CHANNELS != c:
                        continue
                    real = tr._unit(tr._read(files[int(index)]), run.DEVICE)
                    extra = trainer._noise_loss(real, cap, STAGE + int(index), rng)
                    (extra * (0.30 * run.world / len(batch))).backward()
        sync_grads(policy)
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 32 == 0:
            print(
                "Router", r, run.rank, step + 1, "norm", float(norm), "failed", failed, flush=True
            )
    if run.rank == 0:
        save(f"route{r}", dict(policy=policy.state_dict()))
    barrier()
