from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.config import DEFAULT_LEGACY_BINARY_CHECKPOINT, ProjectConfig, RuntimeConfig
from transparent_obstacle_perception.io_utils import imread_unicode, imwrite_unicode
from transparent_obstacle_perception.pipeline import TransparentObstaclePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict masks for image or directory.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model-family", choices=["auto", "mobile_trans_segnet", "legacy_mobilenet_aspp"], default="auto")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, nargs=2, default=(512, 512))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def iter_images(input_path: Path):
    if input_path.is_file():
        yield input_path
        return
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for path in sorted(input_path.glob(ext)):
            yield path


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint
    if checkpoint is None and args.task == "binary" and DEFAULT_LEGACY_BINARY_CHECKPOINT.exists():
        checkpoint = DEFAULT_LEGACY_BINARY_CHECKPOINT
    if checkpoint is None:
        raise ValueError("checkpoint is required when no default local binary checkpoint is available")

    save_dir = args.save_dir or (checkpoint.parent / "predictions")
    save_dir.mkdir(parents=True, exist_ok=True)

    pipeline = TransparentObstaclePipeline(
        ProjectConfig(image_size=tuple(args.image_size)),
        RuntimeConfig(
            task=args.task,
            checkpoint=checkpoint,
            model_family=args.model_family,
            save_dir=save_dir,
            device=args.device,
            use_pretrained_backbone=False,
            threshold=args.threshold,
            model_input_size=tuple(args.image_size),
        ),
    )

    for image_path in iter_images(args.input):
        image = imread_unicode(image_path)
        if image is None:
            continue
        output = pipeline.run(image_bgr=image)
        stem = image_path.stem
        imwrite_unicode(save_dir / f"{stem}_overlay.png", output.overlay)
        imwrite_unicode(save_dir / f"{stem}_mask.png", output.mask * 255)
        imwrite_unicode(save_dir / f"{stem}_edge.png", output.edge * 255)
        print(f"processed {image_path.name} with {pipeline.model_family}")


if __name__ == "__main__":
    main()
