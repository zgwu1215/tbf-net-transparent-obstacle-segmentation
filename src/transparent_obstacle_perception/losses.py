from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        target = target.float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * target, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(target, dim=dims)
        dice = (2.0 * intersection + self.eps) / (union + self.eps)
        return 1.0 - dice.mean()


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


class BinaryLovaszHingeLoss(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits_flat = logits.reshape(-1)
        target_flat = target.reshape(-1).float()
        if logits_flat.numel() == 0:
            return logits_flat.new_zeros(())

        signs = target_flat.mul(2.0).sub(1.0)
        errors = 1.0 - logits_flat * signs
        errors_sorted, perm = torch.sort(errors, descending=True)
        target_sorted = target_flat[perm]
        grad = lovasz_grad(target_sorted)
        return torch.dot(F.relu(errors_sorted), grad)


@dataclass
class LossOutput:
    total: torch.Tensor
    items: Dict[str, float]


class TransparentSegLoss(nn.Module):
    def __init__(
        self,
        task: str = "binary",
        edge_weight: float = 0.25,
        boundary_weight: float = 0.0,
        sobel_boundary_weight: float = 0.0,
        dice_weight: float = 0.5,
        lovasz_weight: float = 0.0,
        pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.task = task
        self.edge_weight = edge_weight
        self.boundary_weight = boundary_weight
        self.sobel_boundary_weight = sobel_boundary_weight
        self.dice_weight = dice_weight
        self.lovasz_weight = lovasz_weight
        self.register_buffer("pos_weight_tensor", torch.tensor([float(pos_weight)], dtype=torch.float32))
        self.register_buffer(
            "sobel_kernel_x",
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "sobel_kernel_y",
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )
        self.bce = nn.BCEWithLogitsLoss()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()
        self.lovasz = BinaryLovaszHingeLoss()

    def _sobel_magnitude(self, tensor: torch.Tensor) -> torch.Tensor:
        sobel_kernel_x = self.sobel_kernel_x.to(device=tensor.device, dtype=tensor.dtype)
        sobel_kernel_y = self.sobel_kernel_y.to(device=tensor.device, dtype=tensor.dtype)
        grad_x = F.conv2d(tensor, sobel_kernel_x, padding=1)
        grad_y = F.conv2d(tensor, sobel_kernel_y, padding=1)
        return torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)

    def _normalized_sobel(self, tensor: torch.Tensor) -> torch.Tensor:
        edge_map = self._sobel_magnitude(tensor)
        scale = edge_map.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return edge_map / scale

    def forward(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor, edge_target: torch.Tensor) -> LossOutput:
        logits = outputs["logits"]
        edge_logits = outputs["edge"]

        if self.task == "binary":
            bce_map = F.binary_cross_entropy_with_logits(
                logits,
                target.float(),
                reduction="none",
                pos_weight=self.pos_weight_tensor.to(device=logits.device, dtype=logits.dtype),
            )
            if self.boundary_weight > 0.0:
                seg_weights = 1.0 + self.boundary_weight * edge_target.float()
                seg_bce = (bce_map * seg_weights).sum() / seg_weights.sum().clamp_min(1.0)
            else:
                seg_bce = bce_map.mean()
            seg_dice = self.dice(logits, target.float())
            seg_lovasz = self.lovasz(logits, target.float())
            seg_sobel = torch.zeros((), device=logits.device)
            if self.sobel_boundary_weight > 0.0:
                pred_boundary = self._normalized_sobel(torch.sigmoid(logits))
                with torch.no_grad():
                    target_boundary = self._normalized_sobel(target.float())
                sobel_weights = 1.0 + edge_target.float()
                sobel_map = F.smooth_l1_loss(pred_boundary, target_boundary, reduction="none")
                seg_sobel = (sobel_map * sobel_weights).sum() / sobel_weights.sum().clamp_min(1.0)
            seg_loss = (
                seg_bce
                + self.dice_weight * seg_dice
                + self.lovasz_weight * seg_lovasz
                + self.sobel_boundary_weight * seg_sobel
            )
        else:
            seg_bce = self.ce(logits, target.long())
            seg_dice = torch.zeros((), device=logits.device)
            seg_lovasz = torch.zeros((), device=logits.device)
            seg_sobel = torch.zeros((), device=logits.device)
            seg_loss = seg_bce

        edge_loss = self.bce(edge_logits, edge_target.float())
        total = seg_loss + self.edge_weight * edge_loss

        return LossOutput(
            total=total,
            items={
                "loss": float(total.detach().cpu()),
                "seg_loss": float(seg_loss.detach().cpu()),
                "edge_loss": float(edge_loss.detach().cpu()),
                "dice_loss": float(seg_dice.detach().cpu()),
                "lovasz_loss": float(seg_lovasz.detach().cpu()),
                "sobel_loss": float(seg_sobel.detach().cpu()),
            },
        )
