from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.config import ProjectConfig
from transparent_obstacle_perception.data import Trans10KDataset
from transparent_obstacle_perception.inference import build_inference_model
from transparent_obstacle_perception.io_utils import imwrite_unicode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize segmentation results on test split.")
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
    parser.add_argument("--data-root", type=Path, default=ProjectConfig().data_root)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--image-size", type=int, nargs=2, default=(384, 384))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "runs" / "binary" / "vis_binary")
    return parser.parse_args()


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().clone()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=image.dtype).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0.0, 1.0)
    image = (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def to_gray_panel(mask: np.ndarray) -> np.ndarray:
    gray = (mask.astype(np.uint8) * 255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def add_title(image: np.ndarray, title: str) -> np.ndarray:
    top = np.full((44, image.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(top, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([top, image])


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    dataset = Trans10KDataset(
        data_root=args.data_root,
        split=args.split,
        task=args.task,
        image_size=tuple(args.image_size),
        augment=False,
    )
    bundle = build_inference_model(
        family=args.model_family,
        variant=args.model_variant,
        checkpoint=args.checkpoint,
        device=device,
        task=args.task,
        use_pretrained_backbone=False,
    )
    model = bundle.model
    model.eval()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    picked = indices[: args.num_samples]

    manifest_lines = [
        f"checkpoint={args.checkpoint}",
        f"model_family={bundle.family}",
        f"split={args.split}",
        f"task={args.task}",
        f"image_size={tuple(args.image_size)}",
        f"seed={args.seed}",
        "",
    ]

    for rank, index in enumerate(picked, start=1):
        item = dataset[index]
        image = item["image"]
        mask = item["mask"]
        image_bgr = denormalize_image(image)

        with torch.no_grad():
            outputs = model(image.unsqueeze(0).to(device))
        logits = outputs["logits"]
        if logits.shape[1] == 1:
            pred = (torch.sigmoid(logits)[0, 0] >= 0.5).cpu().numpy().astype(np.uint8)
            gt = mask.squeeze(0).cpu().numpy().astype(np.uint8)
        else:
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
            gt = mask.cpu().numpy().astype(np.uint8)

        gt_panel = to_gray_panel(gt)
        pred_panel = to_gray_panel(pred)

        canvas = np.hstack(
            [
                add_title(image_bgr, "Image"),
                add_title(gt_panel, "Ground Truth"),
                add_title(pred_panel, "Prediction"),
            ]
        )
        stem = dataset.records[index].image_path.stem
        out_path = args.save_dir / f"sample_{rank}.png"
        imwrite_unicode(out_path, canvas)
        manifest_lines.append(f"sample_{rank}.png <- {dataset.records[index].image_path.name}")
        print(f"saved {out_path.name} from {dataset.records[index].image_path.name}")

    (args.save_dir / "selected_samples.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"saved to {args.save_dir}")


if __name__ == "__main__":
    main()
