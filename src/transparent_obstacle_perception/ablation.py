from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ModelVariant = Literal["full", "fusion", "fusion_ca", "fusion_ca_edge", "fusion_edge_aux", "fusion_detail", "fusion_guided_detail"]


@dataclass(frozen=True)
class AblationPreset:
    name: str
    model_family: str
    model_variant: ModelVariant
    dice_weight: float
    edge_weight: float
    run_name: str
    description: str


ABLATION_PRESETS: dict[str, AblationPreset] = {
    "A0": AblationPreset(
        name="A0",
        model_family="legacy_mobilenet_aspp",
        model_variant="full",
        dice_weight=0.0,
        edge_weight=0.0,
        run_name="binary_A0_baseline",
        description="Baseline: MobileNetV3 + ASPP + BCE only",
    ),
    "A1": AblationPreset(
        name="A1",
        model_family="mobile_trans_segnet",
        model_variant="fusion",
        dice_weight=0.0,
        edge_weight=0.0,
        run_name="binary_A1_fusion",
        description="Low-level high-resolution fusion only",
    ),
    "A2": AblationPreset(
        name="A2",
        model_family="mobile_trans_segnet",
        model_variant="fusion_ca",
        dice_weight=0.0,
        edge_weight=0.0,
        run_name="binary_A2_fusion_ca",
        description="Fusion + Coordinate Attention",
    ),
    "A3": AblationPreset(
        name="A3",
        model_family="mobile_trans_segnet",
        model_variant="fusion_ca_edge",
        dice_weight=0.0,
        edge_weight=0.0,
        run_name="binary_A3_fusion_ca_edge",
        description="Fusion + CA + edge branch",
    ),
    "A4": AblationPreset(
        name="A4",
        model_family="mobile_trans_segnet",
        model_variant="full",
        dice_weight=0.5,
        edge_weight=0.25,
        run_name="binary_A4_full_mtsn",
        description="Full MTSN with Dice + edge supervision",
    ),
}
