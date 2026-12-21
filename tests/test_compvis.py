# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

import torch
from badiff.compvis import UNet, Attention


def test_layout():
    with torch.device("meta"):
        for kl in (False, True):
            n = UNet(kl)
            shape = (1, 4, 32, 32) if kl else (1, 3, 64, 64)
            assert n(torch.empty(shape), 995).sample.shape == shape
            assert n.up_blocks[-2][0].out_layers[0].num_channels == n.config.block_out_channels[1]


def test_head_order():
    net = Attention(64, 4)
    x = torch.randn(2, 64, 4, 4)
    q, k, v = net.qkv(net.norm(x.flatten(2))).reshape(8, 48, 16).chunk(3, dim=1)
    weights = (q.transpose(1, 2) @ k / 4).softmax(-1)
    y = x + net.proj_out((v @ weights.transpose(1, 2)).reshape(2, 64, 16)).reshape_as(x)
    torch.testing.assert_close(net(x), y)
