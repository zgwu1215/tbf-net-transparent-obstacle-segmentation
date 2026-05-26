from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.config import ProjectConfig
from transparent_obstacle_perception.data import Trans10KDataset, collate_batch
from transparent_obstacle_perception.inference import build_inference_model
from transparent_obstacle_perception.metrics import SegmentationMeter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate segmentation model.")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-family",
        choices=[
            "auto",
            "mobile_trans_segnet",
            "legacy_mobilenet_aspp",
            "torchvision_lraspp_mnv3",
            "torchvision_deeplab_mnv3",
            "torchvision_fcn_resnet50",
            "torchvision_deeplab_resnet50",
            "hf_segformer_b0",
        ],
        default="auto",
    )
    parser.add_argument(
        "--model-variant",
        choices=["auto", "full", "fusion", "fusion_ca", "fusion_ca_edge", "fusion_edge_aux", "fusion_detail", "fusion_guided_detail"],
        default="auto",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, nargs=2, default=(512, 512))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig(
        data_root=args.data_root or ProjectConfig().data_root,
        image_size=tuple(args.image_size),
        batch_size=args.batch_size,
    )
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    dataset = Trans10KDataset(cfg.data_root, split=args.split, task=args.task, image_size=cfg.image_size, augment=False)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)

    model = build_inference_model(
        family=args.model_family,
        variant=args.model_variant,
        checkpoint=args.checkpoint,
        device=device,
        task=args.task,
        use_pretrained_backbone=False,
    ).model

    meter = SegmentationMeter(num_classes=2 if args.task == "binary" else cfg.num_classes)
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            outputs = model(images)
            meter.update(outputs["logits"], masks, threshold=cfg.binary_threshold)

    summary = meter.summary()
    result = {
        "miou": float(summary["miou"][0]),
        "pixel_acc": float(summary["pixel_acc"][0]),
        "iou_per_class": summary["iou"].tolist(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    output_path = args.checkpoint.parent / f"eval_{args.split}.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {output_path}")


if __name__ == "__main__":
    main()
