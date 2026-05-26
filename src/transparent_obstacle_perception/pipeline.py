from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .config import ProjectConfig, RuntimeConfig
from .geometry import Calibration, complete_transparent_region
from .inference import build_inference_model


@dataclass
class PipelineOutput:
    mask: np.ndarray
    edge: np.ndarray
    overlay: np.ndarray
    virtual_points: Optional[np.ndarray]
    augmented_points: Optional[np.ndarray]
    geometry_type: Optional[str]


class TransparentObstaclePipeline:
    def __init__(self, project_cfg: ProjectConfig, runtime_cfg: RuntimeConfig) -> None:
        self.project_cfg = project_cfg
        self.runtime_cfg = runtime_cfg
        self.device = self._resolve_device(runtime_cfg.device)
        bundle = build_inference_model(
            family=runtime_cfg.model_family,
            variant="auto",
            checkpoint=runtime_cfg.checkpoint,
            device=self.device,
            task=runtime_cfg.task,
            use_pretrained_backbone=runtime_cfg.use_pretrained_backbone,
        )
        self.model = bundle.model
        self.model_family = bundle.family
        self.model_variant = bundle.variant

    def _resolve_device(self, requested: str) -> torch.device:
        if requested.startswith("cuda") and torch.cuda.is_available():
            return torch.device(requested)
        return torch.device("cpu")

    def _preprocess(self, image_bgr: np.ndarray) -> torch.Tensor:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image_rgb)
        image = image.resize(self.runtime_cfg.model_input_size[::-1], Image.BILINEAR)
        tensor = TF.to_tensor(image)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.unsqueeze(0).to(self.device)

    def predict_mask(self, image_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        x = self._preprocess(image_bgr)
        with torch.no_grad():
            outputs = self.model(x)

        logits = outputs["logits"]
        edge_logits = outputs["edge"]
        if logits.shape[1] == 1:
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            mask = (prob >= self.runtime_cfg.threshold).astype(np.uint8)
        else:
            prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
            mask = np.argmax(prob, axis=0).astype(np.uint8)

        edge = (torch.sigmoid(edge_logits)[0, 0].cpu().numpy() >= 0.5).astype(np.uint8)
        mask = cv2.resize(mask, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        edge = cv2.resize(edge, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return {"mask": mask, "edge": edge}

    def build_overlay(self, image_bgr: np.ndarray, mask: np.ndarray, edge: np.ndarray) -> np.ndarray:
        overlay = image_bgr.copy()
        overlay[mask > 0] = (0, 0, 255)
        overlay[edge > 0] = (0, 255, 255)
        return cv2.addWeighted(image_bgr, 0.6, overlay, 0.4, 0.0)

    def run(
        self,
        image_bgr: np.ndarray,
        points: Optional[np.ndarray] = None,
        calibration: Optional[Calibration] = None,
    ) -> PipelineOutput:
        prediction = self.predict_mask(image_bgr)
        mask = prediction["mask"]
        edge = prediction["edge"]
        overlay = self.build_overlay(image_bgr, mask, edge)

        virtual_points = None
        augmented_points = None
        geometry_type = None
        if points is not None and calibration is not None:
            result = complete_transparent_region(points=points, mask=mask, calibration=calibration)
            virtual_points = result.virtual_points
            augmented_points = result.augmented_points
            geometry_type = result.geometry_type

        return PipelineOutput(
            mask=mask,
            edge=edge,
            overlay=overlay,
            virtual_points=virtual_points,
            augmented_points=augmented_points,
            geometry_type=geometry_type,
        )
