from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.inference import build_inference_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a group of experiment run directories.")
    parser.add_argument("--runs", nargs="+", required=True, help="Run directory names under runs/.")
    parser.add_argument("--output-prefix", required=True, help="Prefix for csv/md output files under runs/.")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    return parser.parse_args()


def parse_best_epoch(log_path: Path) -> int | None:
    if not log_path.exists():
        return None
    best_epoch = None
    best_miou = -1.0
    with log_path.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            try:
                score = float(row["val_miou"])
            except (KeyError, ValueError):
                continue
            if math.isnan(score):
                continue
            epoch = int(row["epoch"])
            if score > best_miou:
                best_miou = score
                best_epoch = epoch
    return best_epoch


def count_parameters(checkpoint: Path, task: str) -> tuple[str, str, float]:
    bundle = build_inference_model(
        family="auto",
        variant="auto",
        checkpoint=checkpoint,
        device=torch.device("cpu"),
        task=task,
        use_pretrained_backbone=False,
    )
    params = sum(param.numel() for param in bundle.model.parameters()) / 1_000_000.0
    return bundle.family, bundle.variant, params


def load_row(run_name: str, task: str) -> dict[str, object]:
    run_dir = PROJECT_ROOT / "runs" / run_name
    eval_path = run_dir / "eval_validation.json"
    checkpoint = run_dir / "best.pt"
    if not eval_path.exists():
        raise FileNotFoundError(f"Missing eval file: {eval_path}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    metrics = json.loads(eval_path.read_text(encoding="utf-8"))
    family, variant, params_m = count_parameters(checkpoint, task)
    ious = metrics["iou_per_class"]
    return {
        "run_name": run_name,
        "family": family,
        "variant": variant,
        "best_epoch": parse_best_epoch(run_dir / "train_log.csv"),
        "miou": float(metrics["miou"]),
        "pixel_acc": float(metrics["pixel_acc"]),
        "iou_background": float(ious[0]),
        "iou_transparent": float(ious[1]) if len(ious) > 1 else float("nan"),
        "params_m": params_m,
        "run_dir": str(run_dir),
    }


def format_float(value: float) -> str:
    return f"{value:.6f}"


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "run_name",
                "family",
                "variant",
                "best_epoch",
                "params_m",
                "miou",
                "pixel_acc",
                "iou_background",
                "iou_transparent",
                "run_dir",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["run_name"],
                    row["family"],
                    row["variant"],
                    row["best_epoch"],
                    f"{row['params_m']:.3f}",
                    format_float(row["miou"]),
                    format_float(row["pixel_acc"]),
                    format_float(row["iou_background"]),
                    format_float(row["iou_transparent"]),
                    row["run_dir"],
                ]
            )


def write_markdown(rows: list[dict[str, object]], output_path: Path) -> None:
    lines = [
        "# 实验组汇总",
        "",
        "| Run | Family | Variant | Best Epoch | Params(M) | mIoU | Pixel Acc | IoU(bg) | IoU(tp) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {run_name} | {family} | {variant} | {best_epoch} | {params_m:.3f} | {miou} | {pixel_acc} | {iou_background} | {iou_transparent} |".format(
                run_name=row["run_name"],
                family=row["family"],
                variant=row["variant"],
                best_epoch=row["best_epoch"] if row["best_epoch"] is not None else "-",
                params_m=row["params_m"],
                miou=format_float(row["miou"]),
                pixel_acc=format_float(row["pixel_acc"]),
                iou_background=format_float(row["iou_background"]),
                iou_transparent=format_float(row["iou_transparent"]),
            )
        )
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = [load_row(run_name, args.task) for run_name in args.runs]
    rows.sort(key=lambda item: item["iou_transparent"], reverse=True)

    csv_path = PROJECT_ROOT / "runs" / f"{args.output_prefix}.csv"
    md_path = PROJECT_ROOT / "runs" / f"{args.output_prefix}.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)
    print(f"saved: {csv_path}")
    print(f"saved: {md_path}")


if __name__ == "__main__":
    main()
