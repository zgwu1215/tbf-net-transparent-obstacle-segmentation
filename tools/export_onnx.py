from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.inference import build_inference_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export segmentation model to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--model-family", choices=["auto", "mobile_trans_segnet", "legacy_mobilenet_aspp"], default="auto")
    parser.add_argument("--image-size", type=int, nargs=2, default=(512, 512))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = build_inference_model(
        family=args.model_family,
        variant="auto",
        checkpoint=args.checkpoint,
        device=torch.device("cpu"),
        task=args.task,
        use_pretrained_backbone=False,
    ).model
    model.eval()

    dummy = torch.randn(1, 3, args.image_size[0], args.image_size[1])

    class Wrapper(torch.nn.Module):
        def __init__(self, net: torch.nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor):
            out = self.net(x)
            return out["logits"], out["edge"]

    wrapper = Wrapper(model)
    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        input_names=["image"],
        output_names=["logits", "edge"],
        opset_version=13,
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "edge": {0: "batch"}},
    )
    print(f"exported to {args.output}")


if __name__ == "__main__":
    main()
