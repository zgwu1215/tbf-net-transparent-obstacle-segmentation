from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training curves from train_log.csv.")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Training Curves")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(args.log.open("r", encoding="utf-8")))
    if not rows:
        raise ValueError(f"Empty log file: {args.log}")

    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_miou = [float(r["val_miou"]) for r in rows]
    pixel_acc = [float(r["pixel_acc"]) for r in rows]

    valid_epochs = [epoch for epoch, score in zip(epochs, val_miou) if not math.isnan(score)]
    valid_miou = [score for score in val_miou if not math.isnan(score)]
    valid_pixel_acc = [score for score in pixel_acc if not math.isnan(score)]

    plt.figure(figsize=(12, 4.5))

    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(epochs, train_loss, marker="o", linewidth=2, color="#c44e52", label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train Loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2 = plt.subplot(1, 2, 2)
    ax2.plot(valid_epochs, valid_miou, marker="o", linewidth=2, color="#4c72b0", label="Val mIoU")
    ax2.plot(valid_epochs, valid_pixel_acc, marker="s", linewidth=2, color="#55a868", label="Pixel Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_title("Validation Metrics")
    ax2.grid(alpha=0.25)
    ax2.legend()

    plt.suptitle(args.title)
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
