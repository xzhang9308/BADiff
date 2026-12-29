# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Unconditional LFM transformer and fixed Euler path."""
import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .common import HOPS
from .router import condition, modulations

FILM_SITES = (11, 19)


class Block(nn.Module):
    """One AdaLN block with checkpoint-compatible named projections."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attn = nn.ModuleDict(
            dict(qkv=nn.Linear(width, 3 * width), proj=nn.Linear(width, width))
        )
        self.mlp = nn.ModuleDict(
            dict(fc1=nn.Linear(width, 4 * width), fc2=nn.Linear(4 * width, width))
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, tokens, condition):
        n, length, width = tokens.shape
        controls = self.adaLN_modulation(condition).view(n, 6, 1, width)

        def residual(x, k):
            norm = F.layer_norm(x, (width,), eps=1e-6)
            return norm * (1 + controls[:, k + 1]) + controls[:, k]

        qkv = self.attn.qkv(residual(tokens, 0)).reshape(n, length, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, length, width)
        )
        tokens = tokens + controls[:, 2] * self.attn.proj(context)
        hidden = F.gelu(self.mlp.fc1(residual(tokens, 3)), approximate="tanh")
        return tokens + controls[:, 5] * self.mlp.fc2(hidden)


class FlowDiT(nn.Module):
    def __init__(self, labels, *, width=1024, depth=24, heads=16):
        super().__init__()
        if labels != 1:
            raise ValueError("Expected an unconditional LFM checkpoint")
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, width), requires_grad=False)
        self.x_embedder = nn.ModuleDict(dict(proj=nn.Conv2d(4, width, 2, stride=2)))
        self.y_embedder = nn.ModuleDict(dict(embedding_table=nn.Embedding(labels, width)))
        self.t_embedder = nn.ModuleDict(
            dict(mlp=nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width)))
        )
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.final_layer = nn.ModuleDict(
            dict(
                adaLN_modulation=nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width)),
                linear=nn.Linear(width, 16),
            )
        )

    @property
    def device(self):
        return self.pos_embed.device

    def forward(self, z, embedding, modulation=None):
        tokens = self.x_embedder.proj(z).flatten(2).transpose(1, 2) + self.pos_embed
        # LFM supplies the final embedding row when y is omitted.
        condition = self.t_embedder.mlp(embedding) + self.y_embedder.embedding_table.weight[-1:]
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, condition)
            if modulation is not None and i in FILM_SITES:
                films, controls = modulation
                hidden = tokens.transpose(1, 2).unsqueeze(-1)
                hidden = films[FILM_SITES.index(i)](hidden, controls)
                tokens = hidden.squeeze(-1).transpose(1, 2)
        bias, gain = self.final_layer.adaLN_modulation(condition).unsqueeze(1).chunk(2, dim=-1)
        tokens = F.layer_norm(tokens, tokens.shape[-1:], eps=1e-6) * (1 + gain) + bias
        patches = self.final_layer.linear(tokens).view(-1, 16, 16, 2, 2, 4)
        return patches.permute(0, 5, 1, 3, 2, 4).reshape(-1, 4, 32, 32)


def _load(folder):
    from diffusers import AutoencoderKL

    weights = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
    if not weights or not all(name.startswith("module.") for name in weights):
        raise ValueError("Expected the published DDP checkpoint for LFM")
    state = {name[7:]: value for name, value in weights.items()}
    with torch.device("meta"):
        net = FlowDiT(state["y_embedder.embedding_table.weight"].shape[0])
    net.load_state_dict(state, strict=True, assign=True)
    decoder, info = AutoencoderKL.from_pretrained(
        str(folder), use_safetensors=True, local_files_only=True, output_loading_info=True
    )
    if (
        any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        )
        or tuple(decoder.config.block_out_channels) != (128, 256, 512, 512)
        or decoder.config.latent_channels != 4
        or decoder.config.sample_size != 256
        or decoder.config.scaling_factor != 0.18215
    ):
        raise ValueError("Incompatible LFM VAE decoder")
    return net, decoder


class Euler:
    def __init__(self, times):
        self.timesteps = times
        self.n = len(times)
        self.indices = {t: i for i, t in enumerate(times)}

    def step(self, velocity, t, state, eta=0.0):
        i = self.indices[t]
        return SimpleNamespace(
            prev_sample=state - velocity / self.n,
            pred_original_sample=state - (1 - i / self.n) * velocity,
        )


def setup(native, root):
    net, decoder = _load(root)
    native.net = net.to(native.device).eval().requires_grad_(False)
    native.decoder = decoder.to(native.device).eval().requires_grad_(False)
    native.scale = 0.18215
    set_grid(native)


def set_grid(native):
    """Build Euler updates for this horizon using the shared transformer and decoder."""
    native.scheduler = Euler(native.times)
    steps = native.horizon
    freq = torch.exp(torch.arange(128, dtype=torch.float32) * (-math.log(10000.0) / 128))
    phase = (torch.arange(steps, 0, -1).float() / steps)[:, None] * freq
    native.embeddings = torch.cat((phase.cos(), phase.sin()), dim=-1).to(native.device)
    # Half-log-SNR spans of the linear path. At the pure-noise endpoint
    # the first half cell provides a finite reference for the next jump.
    snr = [math.log(max(0.5, i) / (steps - i)) for i in range(steps)]
    edges = [(i, h) for i in range(steps) for h in HOPS if i + h < steps]
    native.flow_grid = SimpleNamespace(
        half_log_snr=snr,
        spans={(i, h): snr[i + h] - snr[i] for i, h in edges},
        response={(i, h): h / (steps - i) for i, h in edges},
    )

    native.transitions = {}
    for h in HOPS:
        remaining = torch.arange(steps, h, -1, device=native.device, dtype=torch.float32)
        native.transitions[h] = (
            h / remaining,
            torch.ones_like(remaining),
            (remaining - h) / steps,
        )


class FlowJoint(nn.Module):
    def __init__(self, head, raw_step):
        super().__init__()
        self.head = head
        self.raw_step = raw_step
        self.film = modulations(1024 for _ in FILM_SITES)

    def predict(self, native, state, index, seed, cap, stage):
        controls = condition(native, state, index, cap, stage)
        v = native.epsilon(state, native.times[index], (self.film, controls))
        return v, state - (1 - index / native.horizon) * v
