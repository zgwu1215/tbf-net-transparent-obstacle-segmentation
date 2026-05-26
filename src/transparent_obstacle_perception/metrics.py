from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch


def update_confusion_matrix(
    confusion: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int,
    ignore_index: Optional[int] = None,
) -> np.ndarray:
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    if ignore_index is not None:
        keep = target != ignore_index
        pred = pred[keep]
        target = target[keep]
    valid = (target >= 0) & (target < num_classes)
    pred = pred[valid]
    target = target[valid]
    index = target * num_classes + pred
    hist = np.bincount(index, minlength=num_classes * num_classes)
    confusion += hist.reshape(num_classes, num_classes)
    return confusion


def compute_iou_from_confusion(confusion: np.ndarray) -> Dict[str, np.ndarray]:
    intersection = np.diag(confusion)
    union = confusion.sum(axis=1) + confusion.sum(axis=0) - intersection
    iou = intersection / np.maximum(union, 1.0)
    acc = intersection / np.maximum(confusion.sum(axis=1), 1.0)
    pixel_acc = intersection.sum() / np.maximum(confusion.sum(), 1.0)
    return {
        "iou": iou,
        "miou": np.array([iou.mean()], dtype=np.float64),
        "class_acc": acc,
        "pixel_acc": np.array([pixel_acc], dtype=np.float64),
    }


@dataclass
class SegmentationMeter:
    num_classes: int
    ignore_index: Optional[int] = None

    def __post_init__(self) -> None:
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.float64)

    def update(self, logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> None:
        if logits.shape[1] == 1:
            pred = (torch.sigmoid(logits) > threshold).long().squeeze(1).cpu().numpy()
            target_np = target.long().squeeze(1).cpu().numpy() if target.ndim == 4 else target.long().cpu().numpy()
            update_confusion_matrix(self.confusion, pred, target_np, self.num_classes, self.ignore_index)
            return

        pred = torch.argmax(logits, dim=1).cpu().numpy()
        target_np = target.cpu().numpy()
        update_confusion_matrix(self.confusion, pred, target_np, self.num_classes, self.ignore_index)

    def summary(self) -> Dict[str, np.ndarray]:
        return compute_iou_from_confusion(self.confusion)
