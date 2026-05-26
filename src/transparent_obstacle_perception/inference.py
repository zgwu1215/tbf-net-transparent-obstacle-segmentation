from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from .ablation import ModelVariant
from .models.hf_segformer import HuggingFaceSegFormerB0
from .models.legacy_mobilenet_aspp import LegacyMobileNetV3ASPPSegmentation
from .models.mobile_trans_segnet import MobileTransSegNet
from .models.torchvision_segmentation import (
    TorchvisionDeepLabMobileNetV3,
    TorchvisionDeepLabResNet50,
    TorchvisionFCNResNet50,
    TorchvisionLRASPPMobileNetV3,
)


ModelFamily = Literal[
    "mobile_trans_segnet",
    "legacy_mobilenet_aspp",
    "torchvision_lraspp_mnv3",
    "torchvision_deeplab_mnv3",
    "torchvision_fcn_resnet50",
    "torchvision_deeplab_resnet50",
    "hf_segformer_b0",
]
ResolvableModelFamily = Literal[
    "auto",
    "mobile_trans_segnet",
    "legacy_mobilenet_aspp",
    "torchvision_lraspp_mnv3",
    "torchvision_deeplab_mnv3",
    "torchvision_fcn_resnet50",
    "torchvision_deeplab_resnet50",
    "hf_segformer_b0",
]
ResolvableModelVariant = Literal["auto", "full", "fusion", "fusion_ca", "fusion_ca_edge", "fusion_edge_aux", "fusion_detail", "fusion_guided_detail"]


@dataclass
class InferenceModelBundle:
    model: torch.nn.Module
    family: ModelFamily
    variant: ModelVariant


def load_checkpoint_payload(checkpoint: Path, device: torch.device) -> dict:
    payload = torch.load(checkpoint, map_location=device)
    if isinstance(payload, dict):
        return payload
    if hasattr(payload, "keys"):
        return {"model": payload}
    raise TypeError(f"Unsupported checkpoint format: {type(payload)!r}")


def extract_state_dict(payload: dict[str, object]) -> dict[str, torch.Tensor]:
    state = payload.get("model", payload)
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint state format: {type(state)!r}")
    return state


def infer_model_family_from_state_dict(state: dict[str, torch.Tensor]) -> ModelFamily:
    keys = set(state.keys())
    if any(key.startswith("model.backbone.conv1.") or key.startswith("model.backbone.layer1.") for key in keys):
        if any(key.startswith("model.classifier.0.convs.") for key in keys):
            return "torchvision_deeplab_resnet50"
        if any(key.startswith("model.classifier.4.") for key in keys):
            return "torchvision_fcn_resnet50"
    if any(key.startswith("model.classifier.low_classifier.") or key.startswith("model.classifier.high_classifier.") for key in keys):
        return "torchvision_lraspp_mnv3"
    if any(key.startswith("model.classifier.") and ".convs." in key for key in keys):
        return "torchvision_deeplab_mnv3"
    if any(key.startswith("model.segformer.") or key.startswith("model.decode_head.") for key in keys):
        return "hf_segformer_b0"
    if any(key.startswith("context.") or key.startswith("stage_low.") or key.startswith("edge_head.") for key in keys):
        return "mobile_trans_segnet"
    if any(key.startswith("aspp.") for key in keys):
        return "legacy_mobilenet_aspp"
    raise ValueError("Unable to infer model family from checkpoint keys")


def resolve_model_family(
    family: ResolvableModelFamily,
    payload: dict[str, object] | None,
    device: torch.device,
) -> tuple[ModelFamily, dict[str, torch.Tensor] | None]:
    if family != "auto":
        state = extract_state_dict(payload) if payload is not None else None
        return family, state

    if payload is not None and isinstance(payload.get("model_family"), str):
        state = extract_state_dict(payload)
        return payload["model_family"], state  # type: ignore[return-value]

    if payload is None:
        return "mobile_trans_segnet", None

    state = extract_state_dict(payload)
    return infer_model_family_from_state_dict(state), state


def resolve_model_variant(
    variant: ResolvableModelVariant,
    family: ModelFamily,
    payload: dict[str, object] | None,
) -> ModelVariant:
    if family in {
        "legacy_mobilenet_aspp",
        "torchvision_lraspp_mnv3",
        "torchvision_deeplab_mnv3",
        "torchvision_fcn_resnet50",
        "torchvision_deeplab_resnet50",
        "hf_segformer_b0",
    }:
        return "full"
    if variant != "auto":
        return variant
    if payload is not None:
        if isinstance(payload.get("model_variant"), str):
            return payload["model_variant"]  # type: ignore[return-value]
        cfg = payload.get("config")
        if isinstance(cfg, dict) and isinstance(cfg.get("model_variant"), str):
            return cfg["model_variant"]  # type: ignore[return-value]
    return "full"


def build_inference_model(
    family: ResolvableModelFamily,
    variant: ResolvableModelVariant = "auto",
    checkpoint: Path | None = None,
    device: torch.device = torch.device("cpu"),
    task: str = "binary",
    use_pretrained_backbone: bool = True,
) -> InferenceModelBundle:
    payload = load_checkpoint_payload(checkpoint, device) if checkpoint is not None else None
    family, state = resolve_model_family(family, payload, device)
    variant = resolve_model_variant(variant, family, payload)
    num_classes = 1 if task == "binary" else 12
    if family == "legacy_mobilenet_aspp":
        model = LegacyMobileNetV3ASPPSegmentation(
            num_classes=num_classes,
            use_pretrained=use_pretrained_backbone and checkpoint is None,
        )
    elif family == "torchvision_lraspp_mnv3":
        model = TorchvisionLRASPPMobileNetV3(
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone and checkpoint is None,
        )
    elif family == "torchvision_deeplab_mnv3":
        model = TorchvisionDeepLabMobileNetV3(
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone and checkpoint is None,
        )
    elif family == "torchvision_fcn_resnet50":
        model = TorchvisionFCNResNet50(
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone and checkpoint is None,
        )
    elif family == "torchvision_deeplab_resnet50":
        model = TorchvisionDeepLabResNet50(
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone and checkpoint is None,
        )
    elif family == "hf_segformer_b0":
        model = HuggingFaceSegFormerB0(
            num_classes=num_classes,
            use_pretrained_backbone=use_pretrained_backbone and checkpoint is None,
        )
    elif family == "mobile_trans_segnet":
        model = MobileTransSegNet(
            num_classes=num_classes,
            pretrained_backbone=use_pretrained_backbone and checkpoint is None,
            variant=variant,
        )
    else:
        raise ValueError(f"Unsupported model family: {family}")

    model = model.to(device)
    model.eval()

    if state is not None:
        model.load_state_dict(state, strict=True)

    return InferenceModelBundle(model=model, family=family, variant=variant)
