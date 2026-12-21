# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Four-channel controller for Church LDM and DiT, and the LFM DiT backbone."""

import torch
from torch import nn
from . import flow
from .common import Residual, timesteps
from .ldm import VQHead
from .router import NativeTrajectoryModel, _zero


class FourChannelPolicy(NativeTrajectoryModel):
    def __init__(self, steps):
        super().__init__(steps)
        a = self.adapter
        a.denoiser.stem = nn.Conv2d(4, 16, 3, padding=1)
        a.denoiser.readout = _zero(nn.Conv2d(16, 4, 3, padding=1))
        a.center = torch.zeros(1, 4, 1, 1)
        a.scale = torch.ones_like(a.center)
        a.hop_conditioner.local = nn.Conv2d(8, 8, 3, stride=2, padding=1)
        a.hop_conditioner.delta = _zero(nn.Conv2d(8, 4, 1))
        # Eight texture statistics per native channel plus five context values.
        self.stop[0] = nn.Linear(37, 32)
        self.router.residual[0] = nn.Linear(37, 32)
        self.requires_grad_(False)


class Extended:
    def __init__(self, root, steps, device):
        self.device = device
        self.horizon = steps
        self.times = timesteps(steps, True)
        flow.setup(self, root)

    def joint(self, raw_step):
        head = VQHead()
        head.blocks = nn.ModuleList(
            Residual(c) for c in reversed(self.decoder.config.block_out_channels)
        )
        return flow.FlowJoint(head, raw_step)

    def initial(self, seed):
        return torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(int(seed))).to(
            self.device
        )

    def epsilon(self, state, t, modulation=None):
        i = self.scheduler.indices[t]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=state.is_cuda):
            return self.net(state, self.embeddings[i : i + 1], modulation).float()

    @torch.no_grad()
    def encode(self, rgb):
        return self.decoder.encode(rgb.float()).latent_dist.mode() * self.scale

    def decode(self, latent):
        return self.decoder.decode(latent.float() / self.scale).sample.clamp(-1, 1)
