# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Unconditional CompVis LDM checkpoints. Preserve the original head-major QKV layout."""
import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .common import HOPS, timesteps, Residual
from .ldm import LatentBackbone, VQHead
from .router import Joint


class ResBlock(nn.Module):
    def __init__(self, c, d, width, shift, resize=None):
        super().__init__()
        self.resize = resize
        self.shift = shift
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, d, 3, padding=1)
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(4 * width, d * (1 + shift)))
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, d), nn.SiLU(), nn.Dropout(0), nn.Conv2d(d, d, 3, padding=1)
        )
        self.skip_connection = nn.Identity() if c == d else nn.Conv2d(c, d, 1)

    def forward(self, x, emb):
        h = self.in_layers[1](self.in_layers[0](x))
        if self.resize:
            fn = (
                F.avg_pool2d
                if self.resize == "down"
                else lambda a, k: F.interpolate(a, scale_factor=k, mode="nearest")
            )
            x, h = fn(x, 2), fn(h, 2)
        h = self.in_layers[2](h)
        bias = self.emb_layers(emb)[:, :, None, None]
        if self.shift:
            gain, bias = bias.chunk(2, dim=1)
            h = self.out_layers[0](h) * (1 + gain) + bias
            for layer in list(self.out_layers)[1:]:
                h = layer(h)
        else:
            h = self.out_layers(h + bias)
        return self.skip_connection(x) + h


class Attention(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(32, c)
        self.qkv = nn.Conv1d(c, 3 * c, 1)
        self.proj_out = nn.Conv1d(c, c, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        packed = self.qkv(self.norm(x.flatten(2)))
        q, k, v = (
            packed.reshape(n, self.heads, 3, c // self.heads, h * w).transpose(-1, -2).unbind(2)
        )
        out = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        return x + self.proj_out(out.transpose(-1, -2).reshape(n, c, h * w)).reshape_as(x)


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.op = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Stack(nn.Sequential):
    def forward(self, x, emb):
        for layer in self:
            x = layer(x, emb) if isinstance(layer, ResBlock) else layer(x)
        return x


class UNet(nn.Module):
    def __init__(self, kl):
        super().__init__()
        channels = (192, 384, 384, 768, 768) if kl else (224, 448, 672, 896)
        self.config = SimpleNamespace(block_out_channels=channels)
        width = c = channels[0]
        z = 4 if kl else 3
        attend = range(4) if kl else range(1, 4)

        def attn(d):
            return Attention(d, 8 if kl else d // 32)

        def res(a, b, resize=None):
            return ResBlock(a, b, width, kl, resize)

        self.time_embed = nn.Sequential(
            nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, 4 * width)
        )
        self.input_blocks = nn.ModuleList([Stack(nn.Conv2d(z, c, 3, padding=1))])
        skip = [c]
        for i, d in enumerate(channels):
            for _ in range(2):
                block = Stack(res(c, d))
                if i in attend:
                    block.append(attn(d))
                self.input_blocks.append(block)
                c = d
                skip.append(c)
            if i < len(channels) - 1:
                self.input_blocks.append(Stack(res(c, c, "down") if kl else Down(c)))
                skip.append(c)
        self.middle_block = Stack(res(c, c), attn(c), res(c, c))
        self.output_blocks = nn.ModuleList()
        for i in reversed(range(len(channels))):
            d = channels[i]
            for j in range(3):
                block = Stack(res(c + skip.pop(), d))
                c = d
                if i in attend:
                    block.append(attn(c))
                if i and j == 2:
                    block.append(res(c, c, "up") if kl else Up(c))
                self.output_blocks.append(block)
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, z, 3, padding=1))

    @property
    def dtype(self):
        return self.out[-1].weight.dtype

    @property
    def mid_block(self):
        return self.middle_block

    @property
    def up_blocks(self):
        return list(self.output_blocks)[2::3]

    def forward(self, x, t):
        half = self.config.block_out_channels[0] // 2
        phase = t * torch.exp(
            torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000) / half)
        )
        emb = self.time_embed(torch.cat([phase.cos(), phase.sin()])[None].to(x))
        skip = []
        for block in self.input_blocks:
            x = block(x, emb)
            skip.append(x)
        x = self.middle_block(x, emb)
        for block in self.output_blocks:
            x = block(torch.cat([x, skip.pop()], 1), emb)
        return SimpleNamespace(sample=self.out(x))


def load_parts(state, kl):
    from diffusers import AutoencoderKL, VQModel
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import convert_ldm_vae_checkpoint

    weights = {
        k.removeprefix("model.diffusion_model."): state["model_ema." + k[6:].replace(".", "")]
        for k in state
        if k.startswith("model.diffusion_model.")
    }
    scales = (128, 256, 512, 512) if kl else (128, 256, 512)
    opts = dict(
        block_out_channels=scales,
        down_block_types=("DownEncoderBlock2D",) * len(scales),
        up_block_types=("UpDecoderBlock2D",) * len(scales),
        sample_size=256,
        layers_per_block=2,
        latent_channels=4 if kl else 3,
        scaling_factor=float(state["scale_factor"]) if kl else 1.0,
    )
    with torch.device("meta"):
        net = UNet(kl)
        decoder = AutoencoderKL(**opts) if kl else VQModel(**opts, num_vq_embeddings=8192)
    net.load_state_dict(weights, strict=True, assign=True)
    vae = convert_ldm_vae_checkpoint(state, opts)
    if not kl:
        vae["quantize.embedding.weight"] = state["first_stage_model.quantize.embedding.weight"]
    for key, x in vae.items():
        if ".attentions." in key and x.ndim == 4:
            vae[key] = x.flatten(1)
    decoder.load_state_dict(vae, strict=True, assign=True)
    return net, decoder


class CompVis(LatentBackbone):
    def __init__(self, root, steps, device):
        from diffusers import DDIMScheduler

        self.device = device
        self.horizon = steps
        self.kl = root.name == "church-ldm"
        state = torch.load(root / "model.ckpt", weights_only=True, map_location="cpu", mmap=True)[
            "state_dict"
        ]
        net, decoder = load_parts(state, self.kl)
        self.net = (
            net.eval()
            .requires_grad_(False)
            .to(device, torch.bfloat16 if device.type == "cuda" else torch.float32)
        )
        self.decoder = decoder.eval().requires_grad_(False).to(device)
        self.scale = decoder.config.scaling_factor
        self.scheduler = DDIMScheduler(
            trained_betas=state["betas"].numpy(), clip_sample=False, timestep_spacing="leading"
        )
        self.scheduler.set_timesteps(steps, device=device)
        self.times = self.scheduler.timesteps.tolist()
        assert tuple(self.times) == timesteps(steps, True)
        torch.testing.assert_close(
            self.scheduler.alphas_cumprod, state["alphas_cumprod"], rtol=2e-5, atol=1e-6
        )
        self.alpha = self.scheduler.alphas_cumprod.to(device)
        a = self.alpha[self.times]
        self.transitions = {}
        for hop in HOPS:
            now, nxt = a[:-hop], a[hop:]
            self.transitions[hop] = (
                nxt.sqrt() - ((1 - nxt) * now / (1 - now)).sqrt(),
                nxt.sqrt(),
                (1 - nxt).sqrt(),
            )

    def initial(self, seed):
        if not self.kl:
            return super().initial(seed)
        return torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(int(seed))).to(
            self.device
        )

    @torch.no_grad()
    def encode(self, rgb):
        if not self.kl:
            return super().encode(rgb)
        return self.decoder.encode(rgb.float()).latent_dist.mode() * self.scale

    def decode(self, latent):
        return self.decoder.decode(latent.float() / self.scale).sample.clamp(-1, 1)

    def joint(self, raw_step):
        head = VQHead()
        if self.kl:
            head.blocks = nn.ModuleList(Residual(c) for c in (512, 512, 256, 128))
        return Joint(self, head, raw_step)
