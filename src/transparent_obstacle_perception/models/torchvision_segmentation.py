from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large,
    deeplabv3_resnet50,
    fcn_resnet50,
    lraspp_mobilenet_v3_large,
)


class TorchvisionSegWrapper(nn.Module):
    def __init__(
        self,
        builder: Callable[..., nn.Module],
        *,
        num_classes: int = 1,
        use_pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        weights_backbone = MobileNet_V3_Large_Weights.DEFAULT if use_pretrained_backbone else None
        self.model = builder(weights=None, weights_backbone=weights_backbone, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self.model(x)
        if isinstance(outputs, dict):
            logits = outputs["out"]
        else:
            logits = outputs
        edge = torch.zeros_like(logits[:, :1])
        return {"logits": logits, "edge": edge}


class TorchvisionLRASPPMobileNetV3(TorchvisionSegWrapper):
    def __init__(self, num_classes: int = 1, use_pretrained_backbone: bool = True) -> None:
        super().__init__(
            lraspp_mobilenet_v3_large,
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone,
        )


class TorchvisionDeepLabMobileNetV3(TorchvisionSegWrapper):
    def __init__(self, num_classes: int = 1, use_pretrained_backbone: bool = True) -> None:
        super().__init__(
            deeplabv3_mobilenet_v3_large,
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone,
        )


class TorchvisionResNetSegWrapper(nn.Module):
    def __init__(
        self,
        builder: Callable[..., nn.Module],
        *,
        num_classes: int = 1,
        use_pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        weights_backbone = ResNet50_Weights.DEFAULT if use_pretrained_backbone else None
        self.model = builder(weights=None, weights_backbone=weights_backbone, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self.model(x)
        if isinstance(outputs, dict):
            logits = outputs["out"]
        else:
            logits = outputs
        edge = torch.zeros_like(logits[:, :1])
        return {"logits": logits, "edge": edge}


class TorchvisionFCNResNet50(TorchvisionResNetSegWrapper):
    def __init__(self, num_classes: int = 1, use_pretrained_backbone: bool = True) -> None:
        super().__init__(
            fcn_resnet50,
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone,
        )


class TorchvisionDeepLabResNet50(TorchvisionResNetSegWrapper):
    def __init__(self, num_classes: int = 1, use_pretrained_backbone: bool = True) -> None:
        super().__init__(
            deeplabv3_resnet50,
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone,
        )
