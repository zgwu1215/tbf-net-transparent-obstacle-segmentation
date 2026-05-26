from __future__ import annotations

import torch

from transparent_obstacle_perception.inference import build_inference_model, infer_model_family_from_state_dict
from transparent_obstacle_perception.models.legacy_mobilenet_aspp import LegacyMobileNetV3ASPPSegmentation
from transparent_obstacle_perception.models.mobile_trans_segnet import MobileTransSegNet


def test_infer_model_family_from_state_dict() -> None:
    legacy_state = LegacyMobileNetV3ASPPSegmentation(num_classes=1, use_pretrained=False).state_dict()
    mobile_state = MobileTransSegNet(num_classes=1, pretrained_backbone=False).state_dict()

    assert infer_model_family_from_state_dict(legacy_state) == "legacy_mobilenet_aspp"
    assert infer_model_family_from_state_dict(mobile_state) == "mobile_trans_segnet"


def test_build_inference_model_without_checkpoint_uses_mobile_family() -> None:
    bundle = build_inference_model(
        family="auto",
        checkpoint=None,
        device=torch.device("cpu"),
        task="binary",
        use_pretrained_backbone=False,
    )
    assert bundle.family == "mobile_trans_segnet"
