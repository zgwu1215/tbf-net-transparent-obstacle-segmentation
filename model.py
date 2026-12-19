"""TBF-Net and the three cumulative controls in Table 2."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from scale_selection import ScaleSelection


def conv(cin, cout, k=3, *, groups=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=dilation * (k // 2), groups=groups,
                  dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.Hardswish(inplace=True),
    )


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def mobilenet(pretrained):
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    return mobilenet_v3_large(weights=weights).features


class Encoder(nn.Module):
    """Output strides four and eight, with scale selection in feature block 12."""

    def __init__(self, pretrained):
        super().__init__()
        features = mobilenet(pretrained)
        for i in range(4, 16):
            dw = features[i].block[1][0]
            assert dw.groups == dw.in_channels and dw.kernel_size[0] > 1
            if i in (4, 13):
                dw.stride = (1, 1)
            rate = 1 if i == 4 else 2 if i < 13 else 4
            dw.dilation = (rate, rate)
            dw.padding = tuple(rate * (k // 2) for k in dw.kernel_size)

        self.stage_low = nn.Sequential(*features[:7])
        self.stage_mid = nn.Sequential(*features[7:13])
        self.stage_high = nn.Sequential(*features[13:])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026112702)
            depthwise = self.stage_mid[5].block[1]
            depthwise[0] = ScaleSelection(depthwise[0])

    def forward(self, image):
        low = self.stage_low(image)
        return low, self.stage_high(self.stage_mid(low))


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = conv(960, 256, 1)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(torch.initial_seed() + 54321)
            self.branches = nn.ModuleList(
                conv(256, 256, groups=256, dilation=r) for r in (1, 3, 5)
            )
            self.merge = nn.Conv2d(768, 256, 1, bias=False)
            nn.init.zeros_(self.merge.weight)

    def forward(self, high):
        x = self.project(high)
        return x + self.merge(torch.cat([branch(x) for branch in self.branches], dim=1))


class SpatialGate(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.base = nn.Sequential(conv(320, 256), conv(256, 256))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 76543)
            self.gate = nn.Sequential(
                conv(320, 32, 1), conv(32, 32, groups=32), nn.Conv2d(32, 1, 1)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        return self.base(x) * (0.5 + self.gate(x).sigmoid())


class TBFNet(nn.Module):
    def __init__(self, *, pretrained=False, auxiliary=False):
        super().__init__()
        self.backbone = Encoder(pretrained)
        self.low_project = conv(40, 64, 1)
        seed = torch.initial_seed()
        # Match the independent initialization streams used in the ablation.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(torch.initial_seed() + 12345)
            self.context = Context()
            self.refine = SpatialGate(seed)
            self.decoder = nn.Sequential(conv(256, 256), nn.Dropout2d(0.15), nn.Conv2d(256, 1, 1))
        self.edge_head = None
        if auxiliary:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(2026112801)
                self.edge_head = nn.Sequential(conv(64, 64), conv(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, image):
        low, high = self.backbone(image)
        skip = self.low_project(low)
        context = resize(self.context(high), skip.shape[-2:])
        features = self.refine(torch.cat((skip, context), dim=1))
        logits = resize(self.decoder(features), image.shape[-2:])
        if self.training and self.edge_head is not None:
            return logits, resize(self.edge_head(skip), image.shape[-2:])
        return logits


class Reference(nn.Module):
    """The first two rows of Table 2, both using the same ASPP decoder."""

    def __init__(self, pretrained, modified):
        super().__init__()
        self.backbone = mobilenet(pretrained)
        self.branches = nn.ModuleList([
            self.project(960, 1),
            *(self.project(960, 3, r) for r in (6, 12, 18)),
            nn.Sequential(nn.AdaptiveAvgPool2d(1), self.project(960, 1)),
        ])
        self.aspp = nn.Sequential(self.project(1280, 1), nn.Dropout2d(0.5))
        self.decoder = nn.Sequential(
            self.project(256, 3),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        )
        if modified:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(torch.initial_seed())
                self.backbone = Encoder(pretrained)

    @staticmethod
    def project(channels, k, rate=1):
        return nn.Sequential(
            nn.Conv2d(channels, 256, k, padding=rate * (k // 2), dilation=rate, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )

    def forward(self, image):
        high = self.backbone(image)
        if isinstance(high, tuple):
            high = high[1]
        xs = [branch(high) for branch in self.branches]
        xs[-1] = resize(xs[-1], high.shape[-2:])
        return resize(self.decoder(self.aspp(torch.cat(xs, dim=1))), image.shape[-2:])


VARIANTS = ("reference", "encoder", "decoder", "tbfnet")


def build(variant, *, training=False):
    if variant in ("reference", "encoder"):
        return Reference(training, modified=variant == "encoder")
    if variant in ("decoder", "tbfnet"):
        return TBFNet(pretrained=training, auxiliary=training and variant == "tbfnet")
    raise ValueError(variant)
