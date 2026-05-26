from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.config import ProjectConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and postprocess one binary experiment.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--task", choices=["binary"], default="binary")
    parser.add_argument(
        "--model-family",
        choices=[
            "mobile_trans_segnet",
            "legacy_mobilenet_aspp",
            "torchvision_lraspp_mnv3",
            "torchvision_deeplab_mnv3",
            "torchvision_fcn_resnet50",
            "torchvision_deeplab_resnet50",
            "hf_segformer_b0",
        ],
        required=True,
    )
    parser.add_argument("--model-variant", choices=["full", "fusion", "fusion_ca", "fusion_ca_edge", "fusion_edge_aux", "fusion_detail", "fusion_guided_detail"], default="full")
    parser.add_argument("--data-root", type=Path, default=ProjectConfig().data_root)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, nargs=2, default=(384, 384))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-device", default="cuda")
    parser.add_argument("--vis-device", default="cpu")
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--dice-weight", type=float, default=0.0)
    parser.add_argument("--edge-weight", type=float, default=0.0)
    parser.add_argument("--edge-radius", type=int, default=0)
    parser.add_argument("--boundary-weight", type=float, default=0.0)
    parser.add_argument("--sobel-boundary-weight", type=float, default=0.0)
    parser.add_argument("--lovasz-weight", type=float, default=0.0)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    return parser.parse_args()


def run_command(command: list[str], *, stdout_path: Path | None = None, stderr_path: Path | None = None) -> None:
    stdout_handle = None
    stderr_handle = None
    try:
        if stdout_path is not None:
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            stdout_handle = stdout_path.open("w", encoding="utf-8")
        if stderr_path is not None:
            stderr_path.parent.mkdir(parents=True, exist_ok=True)
            stderr_handle = stderr_path.open("w", encoding="utf-8")

        print("running:", " ".join(command), flush=True)
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=True,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
    finally:
        if stdout_handle is not None:
            stdout_handle.close()
        if stderr_handle is not None:
            stderr_handle.close()


def read_last_epoch(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    lines = [line.strip() for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) <= 1:
        return 0
    return int(lines[-1].split(",", 1)[0])


def train_experiment(args: argparse.Namespace, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.csv"
    last_checkpoint = run_dir / "last.pt"
    best_checkpoint = run_dir / "best.pt"

    if args.force_retrain:
        for path in [log_path, last_checkpoint, best_checkpoint, run_dir / "train_stdout.log", run_dir / "train_stderr.log"]:
            if path.exists():
                path.unlink()

    if read_last_epoch(log_path) >= args.epochs and best_checkpoint.exists():
        print(f"skip train: {args.run_name} already reached {args.epochs} epochs", flush=True)
        return

    if last_checkpoint.exists():
        command = [
            sys.executable,
            "tools/train.py",
            "--resume",
            str(last_checkpoint),
            "--epochs",
            str(args.epochs),
            "--device",
            args.device,
            "--dice-weight",
            str(args.dice_weight),
            "--edge-weight",
            str(args.edge_weight),
            "--edge-radius",
            str(args.edge_radius),
            "--boundary-weight",
            str(args.boundary_weight),
            "--sobel-boundary-weight",
            str(args.sobel_boundary_weight),
            "--lovasz-weight",
            str(args.lovasz_weight),
            "--pos-weight",
            str(args.pos_weight),
        ]
        if args.amp:
            command.append("--amp")
    else:
        command = [
            sys.executable,
            "tools/train.py",
            "--task",
            args.task,
            "--model-family",
            args.model_family,
            "--model-variant",
            args.model_variant,
            "--data-root",
            str(args.data_root),
            "--run-name",
            args.run_name,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--image-size",
            str(args.image_size[0]),
            str(args.image_size[1]),
            "--device",
            args.device,
            "--val-every",
            str(args.val_every),
            "--seed",
            str(args.seed),
            "--dice-weight",
            str(args.dice_weight),
            "--edge-weight",
            str(args.edge_weight),
            "--edge-radius",
            str(args.edge_radius),
            "--boundary-weight",
            str(args.boundary_weight),
            "--sobel-boundary-weight",
            str(args.sobel_boundary_weight),
            "--lovasz-weight",
            str(args.lovasz_weight),
            "--pos-weight",
            str(args.pos_weight),
        ]
        if args.amp:
            command.append("--amp")

    run_command(
        command,
        stdout_path=run_dir / "train_stdout.log",
        stderr_path=run_dir / "train_stderr.log",
    )


def postprocess_experiment(args: argparse.Namespace, run_dir: Path) -> None:
    checkpoint = run_dir / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing best checkpoint: {checkpoint}")

    run_command(
        [
            sys.executable,
            "tools/evaluate.py",
            "--task",
            args.task,
            "--checkpoint",
            str(checkpoint),
            "--model-family",
            "auto",
            "--model-variant",
            "auto",
            "--data-root",
            str(args.data_root),
            "--split",
            "validation",
            "--batch-size",
            "4",
            "--image-size",
            str(args.image_size[0]),
            str(args.image_size[1]),
            "--device",
            args.eval_device,
        ],
        stdout_path=run_dir / "eval_stdout.log",
        stderr_path=run_dir / "eval_stderr.log",
    )

    run_command(
        [
            sys.executable,
            "tools/plot_training_curves.py",
            "--log",
            str(run_dir / "train_log.csv"),
            "--output",
            str(run_dir / "training_curves.png"),
            "--title",
            f"{args.run_name} Training Curves",
        ]
    )

    run_command(
        [
            sys.executable,
            "tools/visualize_test_samples.py",
            "--checkpoint",
            str(checkpoint),
            "--model-family",
            "auto",
            "--model-variant",
            "auto",
            "--data-root",
            str(args.data_root),
            "--split",
            "test",
            "--task",
            args.task,
            "--image-size",
            str(args.image_size[0]),
            str(args.image_size[1]),
            "--device",
            args.vis_device,
            "--num-samples",
            str(args.num_samples),
            "--seed",
            str(args.seed),
            "--save-dir",
            str(run_dir / "vis_binary"),
        ],
        stdout_path=run_dir / "vis_stdout.log",
        stderr_path=run_dir / "vis_stderr.log",
    )


def write_metadata(args: argparse.Namespace, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": args.run_name,
        "task": args.task,
        "model_family": args.model_family,
        "model_variant": args.model_variant,
        "data_root": str(args.data_root),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "image_size": list(args.image_size),
        "device": args.device,
        "eval_device": args.eval_device,
        "vis_device": args.vis_device,
        "val_every": args.val_every,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "dice_weight": args.dice_weight,
        "edge_weight": args.edge_weight,
        "edge_radius": args.edge_radius,
        "boundary_weight": args.boundary_weight,
        "sobel_boundary_weight": args.sobel_boundary_weight,
        "lovasz_weight": args.lovasz_weight,
        "pos_weight": args.pos_weight,
        "amp": bool(args.amp),
    }
    (run_dir / "experiment_config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_dir = PROJECT_ROOT / "runs" / args.run_name
    write_metadata(args, run_dir)
    train_experiment(args, run_dir)
    postprocess_experiment(args, run_dir)
    print(f"finished: {run_dir}")


if __name__ == "__main__":
    main()
