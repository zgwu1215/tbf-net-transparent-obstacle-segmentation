"""Spatial selection in block 12, adapted from LSKNet (Li et al., ICCV 2023).

Original: MCG-NKU, https://github.com/zcablii/LSKNet
License: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/
Changes: keep the original dilated local filter, use quarter-width projections,
add scale disagreement and apply a bounded, identity-initialized residual gain.
"""

import torch
from torch import nn


class ScaleSelection(nn.Conv2d):
    def __init__(self, local):
        channels = local.in_channels
        super().__init__(channels, channels, 3, padding=2, dilation=2,
                         groups=channels, bias=False)
        self.weight = local.weight
        hidden = channels // 4
        self.large = nn.Conv2d(channels, channels, 7, padding=9, dilation=3,
                               groups=channels, bias=False)
        self.local_project = nn.Conv2d(channels, hidden, 1, bias=False)
        self.large_project = nn.Conv2d(channels, hidden, 1, bias=False)
        self.selector = nn.Conv2d(3, 2, 7, padding=3)
        self.expand = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, x):
        local = super().forward(x)
        a = self.local_project(local)
        b = self.large_project(self.large(local))
        pair = torch.cat((a, b), dim=1)
        stats = torch.cat((pair.mean(1, keepdim=True), pair.amax(1, keepdim=True),
                           (a - b).abs().mean(1, keepdim=True)), dim=1)
        alpha, beta = self.selector(stats).sigmoid().chunk(2, dim=1)
        return local * (1 + self.expand(alpha * a + beta * b).tanh())
