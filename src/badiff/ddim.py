# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""BADiff on trailing pixel DDIM grids."""

from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import (
    SEED,
    Residual,
    Sampler,
    history_scale,
    timesteps,
)
from .router import Joint, TrajectoryModel


class PixelPyramid(nn.Module):
    """Budget-conditioned RGB head applied to the final clean estimate."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Residual(3) for _ in range(3))

    def forward(self, image, cap, progress):
        for scale, adapter in zip((4, 2, 1), self.blocks, strict=True):
            x = F.avg_pool2d(image, scale)
            residual = adapter(x, cap, progress) - x
            image = image + F.interpolate(
                residual, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
        return image.clamp(-1, 1)


class PixelBackbone:
    """Frozen RGB epsilon predictor and deterministic DDIM scheduler."""

    def __init__(self, root, steps, device):
        from diffusers import DDIMScheduler, UNet2DModel

        expected = timesteps(steps, latent=False)
        self.horizon = steps
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.scheduler = DDIMScheduler.from_pretrained(
            root / "scheduler" if (root / "scheduler").is_dir() else root,
            local_files_only=True,
            timestep_spacing="trailing",
        )
        self.scheduler.set_timesteps(steps)
        self.times = tuple(self.scheduler.timesteps.tolist())
        cfg = self.scheduler.config
        if (
            cfg.prediction_type != "epsilon"
            or not cfg.clip_sample
            or cfg.thresholding
            or cfg.clip_sample_range != 1
            or cfg.num_train_timesteps != 1000
            or self.times != expected
        ):
            raise ValueError("Expected a clipped epsilon-prediction DDIM schedule")
        self.alpha = self.scheduler.alphas_cumprod.to(self.device)
        self.net = (
            UNet2DModel.from_pretrained(
                root / "unet" if (root / "unet").is_dir() else root,
                torch_dtype=self.dtype,
                local_files_only=True,
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        cfg = self.net.config
        channels = cfg.block_out_channels
        if (cfg.sample_size, cfg.in_channels, cfg.out_channels) != (256, 3, 3) or (
            channels[-1],
            channels[1],
        ) != (512, 128):
            raise ValueError("Expected a compatible 256x256 RGB U-Net")

    def initial(self, seed):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        return torch.randn(
            (1, 3, 256, 256), generator=generator, dtype=torch.float32, device="cpu"
        ).to(self.device)

    def step(self, state, index):
        t = self.times[index]
        cast = (
            torch.autocast("cuda", dtype=self.dtype)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with cast:
            eps = self.net(state.to(self.dtype), t).sample.float()
        return eps, self.scheduler.step(eps, t, state, eta=0.0)


def raw_step(native, state, index, seed):
    eps, result = native.step(state, index)
    return eps, result.pred_original_sample


class DDIM(Sampler):
    def _corrected(self, clean, progress, cap):
        return super()._corrected(clean, progress, cap).clamp(-1, 1)

    @torch.no_grad()
    def teacher(self, seed):
        state = self.native.initial(seed)
        for index in range(self.horizon):
            _, result = self.native.step(state, index)
            state = result.prev_sample
        return result.pred_original_sample.clamp(-1, 1).float()

    def _readout(self, clean, pos, cap):
        return (self.model.head(clean.float(), cap, pos / self.horizon),)

    def _advance(self, eps, clean, corrected, index, hop, cap, history, profile):
        """Apply learned feedback and the history correction to a DDIM jump."""
        progress = (index + 1) / self.horizon
        adjusted = self.policy.hop_adjust(clean, corrected, progress, cap, hop)
        a = self.native.alpha[self.native.times[index]]
        b = self.native.alpha[self.native.times[index + hop]]
        previous = b.sqrt() * clean.float() + (1 - b).sqrt() * eps.float()
        response = b.sqrt() - ((1 - b) * a / (1 - a)).sqrt()
        result = previous + 0.4 * response * (adjusted.float() - clean.float())
        if history is not None and hop > 1:
            prior, prior_clean = history
            span = self.grid.spans[prior, index - prior]
            ratio = min(2.0, self.grid.spans[index, hop] / span)
            gain = self.grid.response[index, hop] * 0.5 * ratio
            if profile != "constant":
                gain *= history_scale(profile, progress)
            result = result + gain * (clean.float() - prior_clean)
        return result


@torch.inference_mode(False)
def build(
    backbone: Path,
    router: Path,
    initial: Path | None,
    steps: int,
    device: torch.device,
    *,
    seed=SEED,
):
    native = PixelBackbone(backbone, steps, device)
    controller = TrajectoryModel(steps)
    state = torch.load(router, map_location="cpu", weights_only=True)
    controller.load_state_dict(state)
    controller.to(device).eval().requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Joint(native, PixelPyramid(), raw_step).to(device)
    if initial is not None:
        model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    return DDIM(native, controller, model.eval())
