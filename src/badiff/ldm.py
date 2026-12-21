# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""BADiff sampler for latent backbones and their RGB decoders."""

import json
from pathlib import Path

import torch
from torch import nn

from .common import (
    HOPS,
    SEED,
    Residual,
    Sampler,
    history_scale,
    timesteps,
)
from .router import Joint, NativeTrajectoryModel


class LatentBackbone:
    """Frozen U-Net and VQ decoder in the original, unscaled latent coordinates."""

    def __init__(self, backbone, steps, device):
        from diffusers import DDIMScheduler, LDMPipeline

        expected = timesteps(steps, latent=True)
        # Some Diffusers versions supply a default scaling_factor absent from
        # the checkpoint. Only the on-disk VQ configuration is authoritative.
        vq = json.loads((backbone / "vqvae" / "config.json").read_text())
        if (
            vq.get("scaling_factor", 1.0) != 1.0
            or vq["latent_channels"] != 3
            or vq["in_channels"] != 3
            or vq["out_channels"] != 3
            or vq["sample_size"] != 256
            or vq["block_out_channels"] != [128, 256, 512]
            or vq["num_vq_embeddings"] != 8192
        ):
            raise ValueError("Expected the unit-scale CelebA-HQ VQ-4 decoder")
        pipe = LDMPipeline.from_pretrained(backbone, local_files_only=True)
        cfg = pipe.unet.config
        if (
            cfg.sample_size != 64
            or cfg.in_channels != 3
            or cfg.out_channels != 3
            or cfg.layers_per_block != 2
            or tuple(cfg.block_out_channels) != (224, 448, 672, 896)
        ):
            raise ValueError("Expected the CelebA-HQ latent U-Net")
        self.device = device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.net = pipe.unet.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.decoder = (
            pipe.vqvae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        )
        self.scheduler = DDIMScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="leading"
        )
        self.scheduler.set_timesteps(steps, device=device)
        self.horizon = steps
        self.times = self.scheduler.timesteps.tolist()
        cfg = self.scheduler.config
        if (
            cfg.num_train_timesteps != 1000
            or tuple(self.times) != expected
            or cfg.prediction_type != "epsilon"
            or cfg.clip_sample
            or cfg.thresholding
            or cfg.beta_schedule != "scaled_linear"
            or cfg.beta_start != 0.0015
            or cfg.beta_end != 0.0195
        ):
            raise ValueError("Unexpected VQ-4 DDIM scheduler or sampling grid")

        # Keep these coefficients in float32 for live jumps and tail replay.
        self.alpha = self.scheduler.alphas_cumprod.to(device)
        a = self.alpha[self.times]
        self.transitions = {}
        for hop in HOPS:
            current, following = a[:-hop], a[hop:]
            factor = following.sqrt() - ((1 - following) * current / (1 - current)).sqrt()
            self.transitions[hop] = (factor, following.sqrt(), (1 - following).sqrt())

    def initial(self, seed):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn((1, 3, 64, 64), generator=generator, dtype=torch.float32, device="cpu")
        return noise.to(self.device) * self.scheduler.init_noise_sigma

    def epsilon(self, state, t):
        if state.is_cuda:
            with torch.autocast("cuda", dtype=self.net.dtype):
                return self.net(state.to(self.net.dtype), t).sample.float()
        return self.net(state, t).sample.float()

    def decode(self, latent):
        return self.decoder.decode(latent.float()).sample.float().clamp(-1, 1)

    @torch.no_grad()
    def encode(self, rgb):
        """Return the unscaled VQ encoder output for controller noise supervision."""
        if rgb.ndim != 4 or rgb.shape[1:] != (3, 256, 256):
            raise ValueError("Expected a batch of 256x256 RGB images")
        return self.decoder.encode(rgb.to(self.device, torch.float32)).latents.float()


def raw_step(native, state, index, seed):
    """Preserve the scheduler's actual terminal sample at the final time."""
    t = native.times[index]
    eps = native.epsilon(state, t)
    step = native.scheduler.step(eps, t, state, eta=0.0)
    clean = step.prev_sample if index == native.horizon - 1 else step.pred_original_sample
    return eps, clean.float()


class VQHead(nn.Module):
    """Apply budget residuals inside the last ResNet of each VQ upsampling block."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Residual(c) for c in (512, 256, 128))

    def forward(self, native, clean, cap, progress):
        handles = []
        try:
            for adapter, block in zip(self.blocks, native.decoder.decoder.up_blocks, strict=True):

                def modify(module, inputs, output, residual=adapter):
                    return residual(output, cap, progress)

                handles.append(block.resnets[-1].register_forward_hook(modify))
            return native.decode(clean)
        finally:
            for handle in handles:
                handle.remove()


class LDM(Sampler):
    def __init__(self, native, policy, model):
        super().__init__(native, policy, model)
        self._last_teacher = None

    @torch.no_grad()
    def teacher(self, seed):
        """Run the complete native trajectory and keep its pre-VQ supervision target."""
        state = self.native.initial(seed)
        for t in self.native.scheduler.timesteps:
            eps = self.native.epsilon(state, t)
            state = self.native.scheduler.step(eps, t, state, eta=0.0).prev_sample
        self._last_teacher = (seed, state.detach().float())
        return self.native.decode(state)

    def teacher_native(self, seed):
        if self._last_teacher is None or self._last_teacher[0] != seed:
            raise ValueError("Call teacher(seed) first to collect the matching latent target")
        return self._last_teacher[1]

    def _readout(self, clean, pos, cap):
        # Never clip to RGB range before VQ quantization.
        return (self.model.head(self.native, clean, cap, pos / self.horizon),)

    def _advance(self, eps, clean, corrected, index, hop, cap, history, profile):
        progress = (index + 1) / self.horizon
        adjusted = self.policy.hop_adjust(clean, corrected, progress, cap, hop)
        factor, signal, noise = self.native.transitions[hop]
        plain = signal[index] * clean.float() + noise[index] * eps.float()
        value = plain + 0.4 * factor[index] * (adjusted.float() - clean.float())
        if history is not None and hop > 1:
            previous, prior_clean = history
            before = self.grid.spans[previous, index - previous]
            ratio = min(2.0, self.grid.spans[index, hop] / before)
            gain = 0.5 * ratio * self.grid.response[index, hop]
            if profile != "constant":
                gain *= history_scale(profile, progress)
            value = value + gain * (clean.float() - prior_clean)
        return value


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
    native = native_for(Path(backbone), steps, torch.device(device))
    policy = policy_for(backbone)(steps)
    weights = torch.load(router, map_location="cpu", weights_only=True)
    policy.load_state_dict(weights)
    policy.to(device).eval().requires_grad_(False)

    # Only the FiLM layers carry over from initialization. The seeded residual
    # blocks have zero output projections and start at the native VQ decode.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = (
            native.joint(raw_step)
            if hasattr(native, "joint")
            else Joint(native, VQHead(), raw_step)
        ).to(device)
    if initial is not None:
        weights = torch.load(initial, map_location="cpu", weights_only=True)
        model.film.load_state_dict({k[5:]: v for k, v in weights.items() if k.startswith("film.")})
    return LDM(native, policy, model.eval())


def policy_for(root):
    name = Path(root).name
    if name == "church-ldm" or name.endswith("-dit"):
        from .extended import FourChannelPolicy

        return FourChannelPolicy
    return NativeTrajectoryModel


def native_for(root, steps, device):
    if (root / "model.ckpt").exists():
        from .compvis import CompVis

        return CompVis(root, steps, device)
    if root.name.endswith("-dit"):
        from .extended import Extended

        return Extended(root, steps, device)
    return LatentBackbone(root, steps, device)
