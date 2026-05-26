from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V3_Large_Weights

from .attention import CoordinateAttention


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Hardswish(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )


class GuidedDetailAggregation(nn.Module):
    def __init__(self, detail_channels: int = 32, semantic_channels: int = 128, out_channels: int = 128) -> None:
        super().__init__()
        self.detail_gate = nn.Sequential(
            nn.Conv2d(detail_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.semantic_gate = nn.Sequential(
            nn.Conv2d(semantic_channels, detail_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(detail_channels),
        )
        self.fuse = nn.Sequential(
            DepthwiseSeparableConv(detail_channels + semantic_channels, out_channels),
            DepthwiseSeparableConv(out_channels, out_channels),
        )

    def forward(self, detail: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        semantic_up = F.interpolate(semantic, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        detail_up = detail * torch.sigmoid(self.semantic_gate(semantic_up))
        semantic_up = semantic_up * torch.sigmoid(self.detail_gate(detail))
        return self.fuse(torch.cat([detail_up, semantic_up], dim=1))


class LRASPPCAHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_ca: bool = True) -> None:
        super().__init__()
        self.project = ConvBNAct(in_channels, out_channels, kernel_size=1)
        self.ca = CoordinateAttention(out_channels, out_channels) if use_ca else nn.Identity()
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = self.project(x)
        context = self.ca(context)
        pooled = self.global_pool(x)
        pooled = F.interpolate(pooled, size=context.shape[-2:], mode="bilinear", align_corners=False)
        return context + pooled


class EdgeRefineHead(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(in_channels, 64, kernel_size=3),
            ConvBNAct(64, 32, kernel_size=3),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileTransSegNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 1,
        pretrained_backbone: bool = True,
        variant: str = "full",
    ) -> None:
        super().__init__()
        valid_variants = {"full", "fusion", "fusion_ca", "fusion_ca_edge", "fusion_edge_aux", "fusion_detail", "fusion_guided_detail"}
        if variant not in valid_variants:
            raise ValueError(f"Unsupported variant: {variant}")

        self.variant = variant
        self.use_low_level_ca = variant in {"full", "fusion_ca", "fusion_ca_edge"}
        self.use_context_ca = variant in {"full", "fusion_ca", "fusion_ca_edge"}
        self.use_edge_head = variant in {"full", "fusion_ca_edge", "fusion_edge_aux"}
        self.use_edge_guidance = variant in {"full", "fusion_ca_edge"}
        self.use_detail_branch = variant in {"fusion_detail", "fusion_guided_detail"}
        self.use_guided_detail = variant in {"fusion_guided_detail"}

        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
        backbone = models.mobilenet_v3_large(weights=weights).features

        self.stage_low = nn.Sequential(*backbone[:7])   # stride=8, channels=40
        self.stage_high = nn.Sequential(*backbone[7:])  # final stride=32, channels=960

        self.low_project = ConvBNAct(40, 64, kernel_size=1)
        self.low_ca = CoordinateAttention(64, 64) if self.use_low_level_ca else nn.Identity()
        self.context = LRASPPCAHead(960, 128, use_ca=self.use_context_ca)
        self.fusion = nn.Sequential(
            ConvBNAct(64 + 128, 128, kernel_size=3),
            ConvBNAct(128, 128, kernel_size=3),
        )
        if self.use_detail_branch:
            self.detail_stem = nn.Sequential(
                ConvBNAct(3, 16, kernel_size=3, stride=2),
                ConvBNAct(16, 24, kernel_size=3, stride=2),
            )
            self.detail_project = ConvBNAct(24, 32, kernel_size=1)
            self.detail_fuse = (
                GuidedDetailAggregation(detail_channels=32, semantic_channels=128, out_channels=128)
                if self.use_guided_detail
                else nn.Sequential(
                    DepthwiseSeparableConv(128 + 32, 128),
                    DepthwiseSeparableConv(128, 128),
                )
            )
        else:
            self.detail_stem = None
            self.detail_project = None
            self.detail_fuse = None
        self.edge_head = EdgeRefineHead(64) if self.use_edge_head else None
        decoder_in_channels = 129 if self.use_edge_guidance else 128
        self.decoder = nn.Sequential(
            ConvBNAct(decoder_in_channels, 128, kernel_size=3),
            nn.Dropout2d(0.15),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[-2:]
        low = self.stage_low(x)
        high = self.stage_high(low)

        low = self.low_ca(self.low_project(low))
        context = self.context(high)
        context = F.interpolate(context, size=low.shape[-2:], mode="bilinear", align_corners=False)

        fused = self.fusion(torch.cat([low, context], dim=1))
        if self.use_detail_branch:
            assert self.detail_stem is not None and self.detail_project is not None and self.detail_fuse is not None
            detail = self.detail_project(self.detail_stem(x))
            if self.use_guided_detail:
                fused = self.detail_fuse(detail, fused)
            else:
                fused = F.interpolate(fused, size=detail.shape[-2:], mode="bilinear", align_corners=False)
                fused = self.detail_fuse(torch.cat([fused, detail], dim=1))
        if self.edge_head is not None:
            edge = self.edge_head(low)
            edge_prob = torch.sigmoid(edge)
        else:
            edge = torch.zeros((x.shape[0], 1, low.shape[-2], low.shape[-1]), dtype=low.dtype, device=low.device)
            edge_prob = edge

        decoder_input = torch.cat([fused, edge_prob], dim=1) if self.use_edge_guidance else fused
        logits = self.decoder(decoder_input)

        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        edge = F.interpolate(edge, size=input_size, mode="bilinear", align_corners=False)
        return {"logits": logits, "edge": edge}
