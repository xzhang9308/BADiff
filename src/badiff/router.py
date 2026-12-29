# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Shared trajectory policies and schedule-conditioned denoiser taps.

Module names follow the router and joint checkpoints. The pixel policy's RGB
estimate is an internal observation. Only the separate output head emits an
image for the encoder.
"""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .common import HOPS, features, timesteps

SIZE = 256


def _scalar(x, value):
    return torch.as_tensor(value, device=x.device, dtype=x.dtype).reshape(-1).expand(len(x))


def _condition(x, progress, cap):
    return torch.stack((2 * _scalar(x, progress) - 1, 2 * (_scalar(x, cap) / 12288).log2()), 1)


def _resize(x, target):
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


def _zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _modulate(x, params):
    gain, bias = params.chunk(2, dim=1)
    return F.silu(x * (1 + gain[:, :, None, None]) + bias[:, :, None, None])


def _differences(x):
    for stride in (1, 2, 4):
        z = x if stride == 1 else F.avg_pool2d(x, stride)
        yield z[..., 1:] - z[..., :-1], z[..., 1:, :] - z[..., :-1, :]


def _rate_features(x, is_rgb):
    """Eleven channel-invariant statistics for the RGB prior and VQ byte predictor."""

    def average(t):
        return t.mean((1, 2, 3))

    means = x.mean((2, 3), keepdim=True)
    values = [
        average(means.abs()).log1p(),
        average((x - means).square()).clamp_min(1e-8).log() * 0.5,
    ]
    for dx, dy in _differences(x):
        absolute = (average(dx.abs()) + average(dy.abs())) * 0.5
        energy = (average(dx.square()) + average(dy.square())) * 0.5
        values.extend((absolute.clamp_min(1e-5).log(), energy.clamp_min(1e-9).log() * 0.5))
    values.extend(
        (
            _scalar(x, math.log2(SIZE) / 4 - 2),
            _scalar(x, math.log2(SIZE / x.shape[-1]) / 3),
            _scalar(x, float(is_rgb)),
        )
    )
    return torch.stack(values, 1)


class RateEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.regressor = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 1))
        self.register_buffer("center", torch.zeros(24))
        self.register_buffer("scale", torch.ones(24))

    @staticmethod
    def features(x):
        dims = (-2, -1)
        values = [x.mean(dims), (x.var(dims, unbiased=False) + 1e-8).log()]
        for pair in _differences(x):
            for delta in pair:
                values.append((delta.square() + 1e-8).sqrt().mean(dims).log())
        return torch.cat(values, dim=1)


class BandAdapter(nn.Module):
    """Three spatial bands used by the controller's RGB observation model."""

    def __init__(self, strength):
        super().__init__()
        self.strength = strength
        self.condition = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 9))
        nn.init.zeros_(self.condition[-1].weight)
        with torch.no_grad():
            self.condition[-1].bias.copy_(torch.tensor([-1.5] * 3 + [-1.0] * 3 + [0.0] * 3))

    def forward(self, x, stats, progress, bpp):
        cond = torch.stack((_scalar(x, progress), _scalar(x, bpp).clamp_min(0.01).log2()), 1)
        mix, threshold, boost = self.condition(torch.cat((stats, cond), 1)).chunk(3, dim=1)
        mix = mix.sigmoid() * self.strength
        threshold = threshold.sigmoid() * 2.5 + 0.02
        boost = boost.tanh() * 0.3 * self.strength
        level, bands = x, []
        for i in range(3):
            coarse = F.avg_pool2d(level, 2)
            band = level - _resize(coarse, level)
            amplitude = (band.square().mean((2, 3), keepdim=True) + 1e-6).sqrt()
            cut = threshold[:, i, None, None, None] * amplitude
            small = torch.minimum(band.abs(), cut) * band.sign()
            bands.append(
                band
                - mix[:, i, None, None, None] * small
                + boost[:, i, None, None, None] * (band - small)
            )
            level = coarse
        for band in reversed(bands):
            level = _resize(level, band) + band
        return level


class RGBPrior(nn.Module):
    def __init__(self):
        super().__init__()
        # The native branch and original head are part of both frozen state dicts.
        self.native_adapter = BandAdapter(0.40)
        self.rgb_adapter = BandAdapter(1.0)
        self.rate = nn.Sequential(
            nn.Linear(11, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        self.head = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 1))
        self.gain = nn.Parameter(torch.tensor([[-1.8, 2.0, -0.3], [-0.5, 2.0, 0.0]]))
        self.rgb_stem = nn.Conv2d(3, 12, 3, padding=1, padding_mode="replicate")
        self.rgb_condition = _zero(nn.Linear(3, 24))
        self.rgb_readout = _zero(nn.Conv2d(12, 3, 3, padding=1, padding_mode="replicate"))

    def forward(self, x, progress, bpp):
        stats = _rate_features(x, True)
        elapsed = _scalar(x, progress)
        log_budget = _scalar(x, bpp).clamp_min(0.01).log()
        log_rate = self.rate(stats).detach().flatten()
        gap = (log_rate - log_budget).clamp(-4, 4)
        filtered = self.rgb_adapter(x, stats, progress, bpp)
        cond = self.rgb_condition(torch.stack((elapsed, log_budget, gap), 1))
        local = 0.15 * self.rgb_readout(_modulate(self.rgb_stem(x), cond)).tanh()
        offset, slope, time_weight = self.gain[1].unbind()
        amplitude = 1.8 * torch.sigmoid(offset + slope * gap + time_weight * elapsed)
        prior = (x + amplitude[:, None, None, None] * (filtered - x + local)).clamp(-1, 1)
        return prior, log_rate


class SpatialDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.down1 = nn.Conv2d(16, 24, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(24, 32, 3, stride=2, padding=1)
        self.context = nn.Sequential(
            nn.Conv2d(32, 32, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, dilation=3, padding=3),
        )
        self.up1 = nn.Conv2d(32, 24, 3, padding=1)
        self.up0 = nn.Conv2d(24, 16, 3, padding=1)
        self.film = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 144))
        self.readout = _zero(nn.Conv2d(16, 3, 3, padding=1))

    def forward(self, x, cond):
        a, b, c = self.film(cond).split((32, 48, 64), dim=1)
        first = _modulate(self.stem(x), a)
        second = _modulate(self.down1(first), b)
        deep = _modulate(self.down2(second), c)
        deep = F.silu(deep + self.context(deep))
        middle = F.silu(second + _resize(self.up1(deep), second))
        return self.readout(F.silu(first + _resize(self.up0(middle), first)))


class HopConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(6, 8, 3, stride=2, padding=1)
        self.film = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16))
        self.delta = _zero(nn.Conv2d(8, 3, 1))

    def forward(self, x, detail, progress, cap, hop):
        cond = torch.stack(
            (
                2 * _scalar(x, progress) - 1,
                (_scalar(x, cap) - 12800) / 2560,
                _scalar(x, hop).log2() / 3,
            ),
            1,
        )
        hidden = self.local(torch.cat((x, detail), dim=1))
        return _resize(self.delta(_modulate(hidden, self.film(cond))), x).tanh()


class DistillAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.denoiser = SpatialDenoiser()
        self.delivery = RGBPrior().requires_grad_(False)
        self.register_buffer("center", torch.zeros(1, 3, 1, 1))
        self.register_buffer("scale", torch.ones(1, 3, 1, 1))
        self.rgb_stem = nn.Conv2d(3, 12, 3, padding=1)
        self.rgb_film = nn.Linear(2, 24)
        self.rgb_readout = _zero(nn.Conv2d(12, 3, 3, padding=1))
        self.hop_conditioner = HopConditioner()

    def predict(self, clean, progress, cap):
        x = clean.float()
        normalized = ((x - self.center) / self.scale).clamp(-6, 6)
        delta = self.denoiser(normalized, _condition(x, progress, cap))
        return x + 1.25 * self.scale * delta.tanh()

    def output(self, rgb, progress, cap):
        x = rgb.float()
        bpp = _scalar(x, cap) * (8 / SIZE**2)
        prior, log_rate = self.delivery(x, progress, bpp)
        gap = log_rate - bpp.log()
        mix = (0.08 + 0.80 * torch.sigmoid(4 * (gap + 0.08)))[:, None, None, None]
        hidden = _modulate(self.rgb_stem(x), self.rgb_film(_condition(x, progress, cap)))
        return (torch.lerp(x, prior, mix) + 0.12 * self.rgb_readout(hidden).tanh()).clamp(-1, 1)


class BudgetRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.tensor([[-0.4, 0.35], [0.0, 0.0]]))

    def forward(self, budget):
        value = (budget.float() - 12800.0) / 2560.0
        return self.coefficients[0] + value[..., None] * self.coefficients[1]


class HopRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = BudgetRouter()
        self.residual = nn.Sequential(
            nn.Linear(29, 32), nn.SiLU(), _zero(nn.Linear(32, len(HOPS)))
        )
        self.register_buffer("log_hops", torch.log2(torch.tensor(HOPS, dtype=torch.float32)))

    def forward(self, inputs, progress, cap, contrast):
        warp, detail = self.prior(cap).unbind(-1)
        coefficient = (warp + detail * torch.tanh(4 * (contrast - 0.5))).clamp(-0.95, 0.95)
        initial_hop = (2 * (1 + coefficient * (1 - 2 * progress))).clamp(1, 8)
        prior_logits = -(initial_hop.log2()[:, None] - self.log_hops).square()
        return self.residual(inputs) + prior_logits


class TrajectoryModel(nn.Module):
    """A grid-specific view of the shared controller and trajectory adapter."""

    latent = False

    def __init__(self, native, first=None):
        super().__init__()
        self.horizon = native.horizon
        self.register_buffer("grid_times", torch.tensor(native.times), persistent=False)
        self.register_buffer("grid_info", native.grid_info, persistent=False)
        self.register_buffer("spans", native.spans, persistent=False)
        if first is not None:
            if type(first) is not type(self):
                raise ValueError("Incompatible shared controller")
            self.adapter, self.rate = first.adapter, first.rate
            self.router, self.stop = first.router, first.stop
            return
        self._init_layers()
        self.router.geometry = nn.Linear(3, len(HOPS), bias=False)
        self.router.spans = nn.Linear(1, 1, bias=False)
        self.adapter.jump_scale = nn.Linear(4, 1, bias=False)
        for layer in (self.router.geometry, self.router.spans, self.adapter.jump_scale):
            nn.init.zeros_(layer.weight)
        self.requires_grad_(False)

    def _init_layers(self):
        self.adapter = DistillAdapter()
        self.rate = RateEstimator()
        self.router = HopRouter()
        self.stop = nn.Sequential(nn.Linear(29, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.stop[-1].weight)
        nn.init.constant_(self.stop[-1].bias, -3.0)

    def check_grid(self, native):
        expected = timesteps(self.horizon, self.latent)
        if (
            native.horizon != self.horizon
            or tuple(native.times) != expected
            or tuple(self.grid_times.tolist()) != expected
            or self.latent != hasattr(native, "epsilon")
        ):
            raise ValueError("The controller and backbone need the same model and sampling grid")

    def _observe(self, corrected, progress, cap):
        corrected = corrected.clamp(-1, 1)
        image = self.adapter.output(corrected, progress, cap)
        normalized = (self.rate.features(image) - self.rate.center) / self.rate.scale.clamp_min(
            1e-6
        )
        log_bytes = self.rate.regressor(normalized).flatten()
        return corrected, image, normalized, log_bytes

    def step(self, clean, progress, cap, previous=None, calls=1):
        x = clean.float()
        p, budget = _scalar(x, progress), _scalar(x, cap)
        estimate = self.adapter.predict(x, p, budget)
        corrected, observation, texture, log_bytes = self._observe(estimate, p, budget)
        thumbnail = F.adaptive_avg_pool2d(observation, (8, 8))
        earlier = thumbnail if previous is None else previous.to(thumbnail)
        if earlier.shape != thumbnail.shape:
            raise ValueError("Expected a matching previous 8×8 thumbnail per sample")
        motion = (thumbnail - earlier).abs().mean((1, 2, 3))
        history = _scalar(x, calls) / self.horizon
        context = torch.stack(
            (
                p,
                history,
                (budget - 12800) / 2560,
                (log_bytes - budget.log()).clamp(-4, 4),
                motion,
            ),
            1,
        )
        inputs = torch.cat((texture.clamp(-6, 6), context), dim=1)
        contrast = observation.std((2, 3), unbiased=False).mean(1)
        logit = self.stop(inputs)
        i = round(progress * self.horizon) - 1
        info = self.grid_info[i]
        result = dict(
            corrected=corrected,
            thumbnail=thumbnail,
            log_bytes=log_bytes,
            stop_logit=logit.flatten(),
            control=torch.cat((features(inputs, logit), info.expand(len(clean), -1)), 1),
            route_logits=(
                self.router(inputs, p, budget, contrast)
                + self.router.geometry(info)
                + self.router.spans(self.spans[i, :, None]).flatten()
            ),
        )
        if not self.latent:
            result["image"] = observation
        return result

    def _adjust(self, clean, corrected, progress, cap, hop):
        x = corrected.float()
        delta = self.adapter.hop_conditioner(x, x - clean.float(), progress, cap, hop)
        return (x + 0.35 * delta).clamp(-1, 1)

    def hop_adjust(self, clean, corrected, progress, cap, hop):
        x = self._adjust(clean, corrected, progress, cap, hop)
        i = round(progress * self.horizon) - 1
        cond = torch.cat((self.grid_info[i], self.spans[i, HOPS.index(hop)].reshape(1)))
        x = x + 0.25 * self.adapter.jump_scale(cond).tanh() * (x - clean.float())
        return x if self.latent else x.clamp(-1, 1)


class NativeTrajectoryModel(TrajectoryModel):
    """Route in standardized latent coordinates without decoding."""

    latent = True

    def _init_layers(self):
        super()._init_layers()
        self.rate.native_regressor = deepcopy(self.adapter.delivery.rate)

    def _observe(self, corrected, progress, cap):
        unit = (corrected - self.adapter.center) / self.adapter.scale.clamp_min(1e-6)
        log_bpp = self.rate.native_regressor(_rate_features(corrected.float(), False)).flatten()
        return corrected, unit, self.rate.features(unit), log_bpp + math.log(SIZE**2 / 8)

    def _adjust(self, clean, corrected, progress, cap, hop):
        x = corrected.float()
        scale = self.adapter.scale.clamp_min(1e-6)
        unit = ((x - self.adapter.center) / scale).clamp(-6, 6)
        detail = ((x - clean.float()) / scale).clamp(-6, 6)
        delta = self.adapter.hop_conditioner(unit, detail, progress, cap, hop)
        return x + 0.35 * scale * delta


class Modulation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, 48), nn.SiLU(), _zero(nn.Linear(48, 2 * channels))
        )

    def forward(self, value, condition):
        with torch.autocast("cuda", enabled=False):
            gain, bias = self.layers(condition).tanh().chunk(2)
            x = value.float()
            scale = x.detach().square().mean((2, 3), keepdim=True).sqrt().clamp_min(0.01)
            return (x + 0.04 * (gain[:, None, None] * x + bias[:, None, None] * scale)).to(
                value.dtype
            )


def modulations(channels):
    """Initialize both taps, then extend their conditioning to include grid geometry."""
    taps = nn.ModuleList(Modulation(c) for c in channels)
    for tap in taps:
        tap.layers[0] = nn.Linear(7, 48)
    return taps


def condition(native, state, index, cap, stage):
    budget = (cap - 12800) / 2560
    t = (index + 1) / native.horizon
    base = state.new_tensor([budget, t, stage, budget * stage], dtype=torch.float32)
    return torch.cat((base, native.grid_info[index]))


class Joint(nn.Module):
    """Trainable FiLM and output layers. The frozen U-Net stays outside the state dict."""

    def __init__(self, native, head, raw_step):
        super().__init__()
        self.head = head
        self.raw_step = raw_step
        channels = native.net.config.block_out_channels
        self.film = modulations((channels[-1], channels[1]))

    def predict(self, native, state, index, seed, cap, stage):
        controls = condition(native, state, index, cap, stage)
        handles = []
        try:
            for layer, film in zip(
                (native.net.mid_block, native.net.up_blocks[-2]), self.film, strict=True
            ):

                def modify(module, inputs, output, adapter=film):
                    return adapter(output, controls)

                handles.append(layer.register_forward_hook(modify))
            return self.raw_step(native, state, index, seed)
        finally:
            for handle in handles:
                handle.remove()
