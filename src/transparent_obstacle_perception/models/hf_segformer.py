from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class HuggingFaceSegFormerB0(nn.Module):
    def __init__(self, num_classes: int = 1, use_pretrained_backbone: bool = True) -> None:
        super().__init__()
        if use_pretrained_backbone:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/segformer-b0-finetuned-ade-512-512",
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            config = SegformerConfig(num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self.model(pixel_values=x)
        logits = F.interpolate(outputs.logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        edge = torch.zeros_like(logits[:, :1])
        return {"logits": logits, "edge": edge}
