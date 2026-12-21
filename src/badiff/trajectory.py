# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Learn the clock, early exit, rate estimates and adapter on two successive policies."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from . import ddim, ldm
from .bootstrap import CAPS, detail_norm
from .common import HOPS, valid_hops
from .metrics import encoder
from .probe import codec_sample
from .router import SIZE, _rate_features
from .train import population_distance

PROGRESS = (0.04, 0.28, 0.48, 0.66, 0.81, 0.94, 1.0)
UPDATES = 768
ROUND_SIZE = 48
RATES = dict(adapter=0.00015, rate=0.0008, router=0.0014, stop=0.0014)


def _pixels(x):
    return ((x.detach().clamp(-1, 1) + 1) * 127.5).round().byte()[0].cpu()


def _unit(pixels, device):
    if isinstance(pixels, np.ndarray):
        pixels = torch.from_numpy(pixels.copy()).permute(2, 0, 1)
    return pixels[None].to(device).float() / 127.5 - 1


def _embedding(net, x):
    return net((x.float() + 1) * 0.5)[0].flatten(1)


def _read(path):
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE) or image.mode != "RGB":
            raise ValueError(f"Expected a 256px square RGB image at {path}")
        return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)


@torch.no_grad()
def _reference(net, files, device):
    """Whiten the leading 12 Inception coordinates of the supplied training split."""
    batches = []
    for i in range(0, len(files), 8):
        batch = torch.stack([_read(path) for path in files[i : i + 8]])
        batches.append(_embedding(net, batch.to(device).float() / 127.5 - 1).cpu())
    vectors = torch.cat(batches)
    center = vectors.mean(0)
    _, sv, vh = torch.linalg.svd((vectors - center).double(), full_matrices=False)
    projection = (vh[:12].T * (math.sqrt(len(vectors) - 1) / sv[:12].clamp_min(1e-6))).float()
    return files, center.to(device), projection.to(device)


def _noise_schedule(count, updates, seed):
    """Disjoint halves, with 1,024 real images spread over 384 slots per round."""
    slots = len(CAPS) * len(range(0, updates, 4))
    if updates <= 0 or count % 2 or count < 2 * slots:
        raise ValueError("Expected enough real images to fill every noise supervision slot")
    order = np.random.default_rng(seed).permutation(count).reshape(2, -1)
    rounds = tuple(np.array_split(row, slots) for row in order)
    covered = np.concatenate([indices for batches in rounds for indices in batches])
    if not np.array_equal(np.sort(covered), np.arange(count)):
        raise ValueError("Noise supervision must cover every real training image exactly once")
    return rounds


def _observe_now(position, horizon, chosen, count):
    """Select seven ordered visits online, leaving the policy's actual path untouched.

    If even the fastest continuation leaves enough distinct visits, wait for the
    desired fraction. Otherwise take this visit now. The last target is terminal.
    """
    if not chosen:
        return position == horizon and count == len(PROGRESS) - 1
    remaining = 1 + math.ceil((horizon - position - chosen) / max(HOPS))
    return position / horizon >= PROGRESS[count] or remaining < len(PROGRESS) - count


def _quality(packet, cap):
    ratio = packet["visual_bytes"] / cap
    if not packet["delivered"]:
        return 1.5 + max(0.0, math.log(ratio))
    return 0.70 * packet["lpips"] + 1.5 * packet["semantic"] + 0.025 * ratio


def _label(rows, cap, horizon):
    """Price a local action against the measured future of this same trajectory."""
    if len(rows) != len(PROGRESS) or rows[-1]["index"] != horizon - 1 or rows[-1]["branches"]:
        raise ValueError("Incomplete trajectory supervision")
    after = rows[-1]
    after["stop"] = float(after["packet"]["delivered"])
    unit_cost = 0.20 / horizon
    future = _quality(after["packet"], cap) + unit_cost * after["calls"]
    for row in reversed(rows[:-1]):
        costs = {}
        for hop, branch in row["branches"].items():
            span = max(0, after["index"] - row["index"] - hop)
            remaining = max(0.0, future - unit_cost * after["calls"]) + unit_cost * (1 + span / hop)
            delivery = _quality(branch["packet"], cap) + unit_cost
            costs[hop] = 0.65 * delivery + 0.35 * remaining + 0.50 * min(1.0, branch["error"])
        best = min(costs, key=costs.get)
        row["route"] = HOPS.index(best)
        immediate = _quality(row["packet"], cap)
        later = max(0.0, future - unit_cost * row["calls"])
        row["stop"] = float(
            row["packet"]["delivered"] and immediate <= min(later, costs[best]) + 0.015
        )
        future = min(future, immediate + unit_cost * row["calls"])
        after = row


def _log_bytes(rate, image):
    features = (rate.features(image.float()) - rate.center) / rate.scale.clamp_min(1e-6)
    return rate.regressor(features).flatten()


def _calibrate(log_bytes, packet):
    target = log_bytes.new_full(log_bytes.shape, math.log(packet["visual_bytes"]))
    return F.smooth_l1_loss(log_bytes, target, beta=0.15)


def _pressure(log_bytes, cap):
    return F.softplus(5 * (log_bytes - math.log(cap))).mean() / 5


def _visit(count, step, round_id, channel, seed):
    cycle, offset = divmod(step, count * len(PROGRESS))
    rng = np.random.default_rng([seed, round_id, channel, cycle])
    return divmod(int(rng.permutation(count * len(PROGRESS))[offset]), len(PROGRESS))


class _Trainer:
    def __init__(self, model, native, controller, output, device, seed):
        import lpips

        controller.check_grid(native)
        if model not in ("ddim", "ldm", "dit") or controller.latent != (model != "ddim"):
            raise ValueError("Expected a matching backbone and trajectory controller")
        self.latent = controller.latent
        self.seed = seed
        self.raw_step = ldm.raw_step if self.latent else ddim.raw_step
        self.native, self.policy = native, controller.eval()
        self.device, self.output = device, Path(output)
        self.net = encoder(device)
        self.metric = lpips.LPIPS(net="squeeze").to(device).eval().requires_grad_(False)
        self.probes = 0
        self.probe_seconds = 0.0

    def _readout(self, out, progress, cap):
        if not self.latent:
            return out["image"]
        return self.policy.adapter.output(self.native.decode(out["corrected"]), progress, cap)

    def _jump(self, index, hop, eps, clean, corrected, cap):
        """Return the adapted jump, the stock DDIM prediction and its clean-image response."""
        native = self.native
        progress = (index + 1) / native.horizon
        adjusted = self.policy.hop_adjust(clean, corrected, progress, cap, hop)
        if self.latent:
            factor, signal, noise = native.transitions[hop]
            response = factor[index]
            plain = signal[index] * clean + noise[index] * eps
        else:
            a = native.alpha[native.times[index]]
            b = native.alpha[native.times[index + hop]]
            response = b.sqrt() - ((1 - b) * a / (1 - a)).sqrt()
            plain = b.sqrt() * clean + (1 - b).sqrt() * eps
        return plain + 0.4 * response * (adjusted - clean), plain, response

    def _dense(self, state, index, eps, hops):
        """Fork the full sampler at a visited state and share its first epsilon."""
        native = self.native
        for n in range(1, max(hops, default=0) + 1):
            k = index + n - 1
            t = native.times[k]
            if n == 1 or self.latent:
                noise = eps if n == 1 else native.epsilon(state, t)
                state = native.scheduler.step(noise, t, state, eta=0.0).prev_sample
            else:
                _, result = native.step(state, k)
                state = result.prev_sample
            if n in hops:
                yield n, state

    def _measure(self, images, seed, cap, target, target_feature):
        packets = {}
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {
                h: pool.submit(codec_sample, self.output, x.permute(1, 2, 0).numpy(), seed, cap)
                for h, x in images.items()
            }
            for h, job in jobs.items():
                packet, decoded = job.result()
                packet["raw"] = images[h]
                if decoded is not None:
                    x = _unit(decoded, self.device)
                    packet["lpips"] = float(self.metric(x, target).item())
                    feature = _embedding(self.net, x)
                    packet["semantic"] = float(
                        (1 - F.cosine_similarity(feature, target_feature)).item()
                    )
                packets[h] = packet
        self.probes += len(packets)
        self.probe_seconds += perf_counter() - start
        return packets

    @torch.no_grad()
    def collect(self, seed, cap, pair):
        """Disable exits while labelling both stopping and continuation actions."""
        native, policy = self.native, self.policy
        target = _unit(pair["full_rgb"], self.device)
        target_feature = _embedding(self.net, target)
        state, previous = native.initial(seed), None
        index = calls = 0
        rows = []
        while True:
            calls += 1
            progress = (index + 1) / native.horizon
            eps, clean = self.raw_step(native, state, index, seed)
            out = policy.step(clean, progress, cap, previous, calls)
            hops = valid_hops(index, native.horizon)
            chosen = hops[int(out["route_logits"][0, : len(hops)].argmax())] if hops else 0
            if _observe_now(index + 1, native.horizon, chosen, len(rows)):
                row = dict(
                    index=index,
                    calls=calls,
                    chosen=chosen,
                    clean=clean.half().cpu(),
                    eps=eps.half().cpu(),
                    branches={},
                    previous=None if previous is None else previous.half().cpu(),
                )
                if self.latent:
                    row["observed"] = out["corrected"].float().cpu()
                images = {0: _pixels(self._readout(out, progress, cap))}
                for hop, dense in self._dense(state, index, eps, hops):
                    pred, plain, response = self._jump(
                        index, hop, eps, clean, out["corrected"], cap
                    )
                    j = index + hop
                    p = (j + 1) / native.horizon
                    _, next_clean = self.raw_step(native, pred, j, seed)
                    branch = policy.step(next_clean, p, cap, out["thumbnail"], calls + 1)
                    images[hop] = _pixels(self._readout(branch, p, cap))
                    error = (pred - dense).abs().mean() / (dense - state).abs().mean().clamp_min(
                        0.005
                    )
                    row["branches"][hop] = dict(
                        residual=(dense - plain).half().cpu(),
                        scale=max(0.002, abs(float(response))),
                        error=float(error),
                    )
                packets = self._measure(images, seed, cap, target, target_feature)
                row["packet"] = packets.pop(0)
                for hop, packet in packets.items():
                    row["branches"][hop]["packet"] = packet
                rows.append(row)
            if not chosen:
                break
            state, _, _ = self._jump(index, chosen, eps, clean, out["corrected"], cap)
            previous = out["thumbnail"]
            index += chosen
        _label(rows, cap, native.horizon)
        return rows

    def _loss(self, cap, pair, row, rng):
        policy, device = self.policy, self.device
        index = row["index"]
        progress = (index + 1) / self.native.horizon
        clean = row["clean"].to(device).float()
        previous = row["previous"]
        if previous is not None:
            previous = previous.to(device).float()
        # The pressure term differentiates through the estimated bytes into the
        # adapter. Only calibration against real packets can update the regressors.
        policy.rate.requires_grad_(False)
        try:
            out = policy.step(clean, progress, cap, previous, row["calls"])
            image = self._readout(out, progress, cap)
            budget = _pressure(out["log_bytes"], cap)
            if self.latent:
                budget = 0.5 * (budget + _pressure(_log_bytes(policy.rate, image), cap))
        finally:
            policy.rate.requires_grad_(True)

        full = _unit(pair["full_rgb"], device)
        capped = _unit(pair["budgets"][cap], device)
        pixels = 0.7 * F.l1_loss(image, full) + 0.3 * F.l1_loss(image, capped)
        details = F.l1_loss(detail_norm(image), detail_norm(full))
        choices = [row["packet"], *(b["packet"] for b in row["branches"].values())]
        packet = choices[int(rng.integers(len(choices)))]
        length = _log_bytes(policy.rate, _unit(packet["raw"], device))
        calibration = _calibrate(length, packet)
        if self.latent:
            # This latent belongs to the exact image sent to JPEG XL during collection.
            features = _rate_features(row["observed"].to(device), False)
            estimate = policy.rate.native_regressor(features).flatten() + math.log(SIZE**2 / 8)
            calibration = 0.5 * (calibration + _calibrate(estimate, row["packet"]))

        stop = F.binary_cross_entropy_with_logits(
            out["stop_logit"], image.new_tensor([row["stop"]])
        )
        route = distilled = image.new_zeros(())
        if row["branches"]:
            target = row["route"]
            hop = HOPS[target] if rng.random() < 0.7 else row["chosen"]
            branch = row["branches"][hop]
            logits = out["route_logits"][:, : len(row["branches"])]
            route = F.cross_entropy(logits, torch.tensor([target], device=device))
            eps = row["eps"].to(device).float()
            pred, plain, _ = self._jump(index, hop, eps, clean, out["corrected"], cap)
            residual = branch["residual"].to(device).float()
            scale = branch["scale"]
            distilled = F.smooth_l1_loss((pred - plain) / scale, residual / scale, beta=0.035)
        loss = pixels + 1.25 * details + 0.65 * distilled + 0.16 * budget + 0.65 * calibration
        loss = loss + 0.13 * (stop + route) if self.latent else loss + 0.13 * stop + 0.13 * route
        return loss, image

    def _semantic(self, image, target, bank, i, center, projection, cap, seed):
        raw = _pixels(image).permute(1, 2, 0).numpy()
        packet, decoded = codec_sample(self.output, raw, seed, cap)
        if decoded is not None:
            # Use the actual decode in the forward pass and the identity gradient.
            image = image + (_unit(decoded, self.device) - image).detach()
        feature = _embedding(self.net, image)
        fidelity = (1 - F.cosine_similarity(feature, target)).mean()
        if not packet["delivered"]:
            return 0.65 * fidelity
        projected = ((feature - center) @ projection)[0]
        _, population = population_distance(projected, bank, i)
        bank[i] = projected.detach()
        return 1.5 * fidelity + 0.075 * population

    def _noise_loss(self, real, cap, seed, rng):
        native = self.native
        margin = native.horizon // 20
        index = int(rng.integers(margin, native.horizon - margin))
        with torch.no_grad():
            source = real.to(self.device)
            if self.latent:
                source = native.encode(source).float()
            alpha = native.alpha[native.times[index]]
            gen = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(source.shape, device=self.device, dtype=source.dtype, generator=gen)
            if hasattr(native, "flow_grid"):
                signal = index / native.horizon
                state = signal * source + (1 - signal) * noise
            else:
                state = alpha.sqrt() * source + (1 - alpha).sqrt() * noise
            _, clean = self.raw_step(native, state, index, seed)
        corrected = self.policy.step(clean, (index + 1) / native.horizon, cap)["corrected"]
        if hasattr(native, "flow_grid"):
            est = (state - signal * corrected) / (1 - signal)
            return F.mse_loss(est, noise) * min(1.0, ((1 - signal) / signal) ** 2)
        eps = (state - alpha.sqrt() * corrected) / (1 - alpha).sqrt()
        return F.mse_loss(eps, noise) * min(1.0, float((1 - alpha) / alpha))

    def fit(self, round_id, seeds, teachers, reference, noise_batches, updates, folder):
        samples = {cap: [] for cap in CAPS}
        for seed in seeds:
            for cap in CAPS:
                # Labels can exceed 2 GiB per round in pixel space. Each shard
                # lives only for this fit. Map the tensors on demand by visit.
                path = folder / f"{seed}-{cap}.pt"
                torch.save(self.collect(seed, cap, teachers[seed]), path)
                samples[cap].append(
                    torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                )
            print(
                "router labels",
                round_id,
                seed,
                "probes",
                self.probes,
                "probe and scoring seconds",
                round(self.probe_seconds, 2),
                flush=True,
            )

        real, center, projection = reference
        policy = self.policy.requires_grad_(True)
        policy.adapter.delivery.requires_grad_(False)
        torch.manual_seed(self.seed + round_id)
        groups = [
            dict(params=[p for p in getattr(policy, name).parameters() if p.requires_grad], lr=lr)
            for name, lr in RATES.items()
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=0.001)
        with torch.no_grad():
            targets = torch.cat(
                [
                    _embedding(self.net, _unit(teachers[seed]["full_rgb"], self.device))
                    for seed in seeds
                ]
            )
        banks = {cap: ((targets - center) @ projection).detach().clone() for cap in CAPS}
        history = []
        used = []
        for step in range(updates):
            rng = np.random.default_rng([self.seed, round_id, step])
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for channel, cap in enumerate(CAPS):
                i, k = _visit(len(seeds), step, round_id, channel, self.seed)
                seed = seeds[i]
                loss, image = self._loss(cap, teachers[seed], samples[cap][i][k], rng)
                if step % 3 == 0:
                    loss = loss + self._semantic(
                        image, targets[i : i + 1], banks[cap], i, center, projection, cap, seed
                    )
                (loss / len(CAPS)).backward()
                total += float(loss.detach()) / len(CAPS)
                if step % 4 == 0:
                    # Accumulate one image at a time to bound VQ/U-Net memory.
                    # The mean weight per budget is independent of batch size.
                    slot = (step // 4) * len(CAPS) + channel
                    ids = noise_batches[slot]
                    weight = 0.30 / (len(CAPS) * len(ids))
                    for index in ids:
                        index = int(index)
                        source = _unit(_read(real[index]), self.device)
                        extra = self._noise_loss(source, cap, self.seed + index, rng)
                        (weight * extra).backward()
                        total += weight * float(extra.detach())
                        used.append(index)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append(total)
            if (step + 1) % 32 == 0 or step + 1 == updates:
                print(
                    "router fit",
                    round_id,
                    step + 1,
                    "/",
                    updates,
                    "loss",
                    np.mean(history[-32:]),
                    flush=True,
                )
        policy.zero_grad(set_to_none=True)
        policy.requires_grad_(False)
        print("router round", round_id, "real images", len(used), flush=True)
        return used


def train_router(
    model,
    native,
    controller,
    real,
    output,
    device,
    teachers,
    *,
    seed,
    updates=UPDATES,
    round_size=ROUND_SIZE,
):
    """Refit the bootstrapped controller twice and save its frozen inference state."""
    if round_size < 2 or len(teachers) < 2 * round_size:
        raise ValueError("Expected two disjoint batches of teacher seeds")
    if updates == UPDATES and (
        len(real) != 2048 or round_size != ROUND_SIZE or len(teachers) != 128
    ):
        raise ValueError("Expected 2,048 real images and two 48-seed batches from 128 teachers")
    batches = _noise_schedule(len(real), updates, seed)
    trainer = _Trainer(model, native, controller, output, device, seed)
    reference = _reference(trainer.net, real, device)
    seen = []
    for i, noise_batches in enumerate(batches):
        seeds = list(teachers)[i * round_size : (i + 1) * round_size]
        with TemporaryDirectory(dir=trainer.output) as tmp:
            seen.extend(
                trainer.fit(i + 1, seeds, teachers, reference, noise_batches, updates, Path(tmp))
            )
    if sorted(seen) != list(range(len(real))):
        raise RuntimeError("Incomplete real-image noise supervision")
    path = trainer.output / "model.pt"
    torch.save({key: value.detach().cpu() for key, value in controller.state_dict().items()}, path)
    return path
