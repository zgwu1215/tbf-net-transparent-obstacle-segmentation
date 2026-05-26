from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.ablation import ABLATION_PRESETS
from transparent_obstacle_perception.config import ProjectConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run binary ablation experiments sequentially.")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["A0", "A1", "A2", "A3", "A4"],
        choices=sorted(ABLATION_PRESETS.keys()),
        help="Ablation presets to train/evaluate in order.",
    )
    parser.add_argument("--task", choices=["binary"], default="binary")
    parser.add_argument("--data-root", type=Path, default=ProjectConfig().data_root)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, nargs=2, default=(384, 384))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-device", default="cuda")
    parser.add_argument("--vis-device", default="cpu")
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--run-name-suffix", default="", help="Suffix appended to each preset run directory name.")
    parser.add_argument("--report-tag", default="", help="Tag used to write separate summary markdown/csv files.")
    parser.add_argument("--force-retrain", action="store_true", help="Retrain even if train_log already reached target epochs.")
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


def read_train_rows(log_path: Path) -> list[dict[str, str]]:
    if not log_path.exists():
        return []
    with log_path.open("r", encoding="utf-8", newline="") as fp:
        return [row for row in csv.DictReader(fp)]


def is_complete(run_dir: Path, epochs: int) -> bool:
    rows = read_train_rows(run_dir / "train_log.csv")
    if not rows:
        return False
    last_epoch = int(rows[-1]["epoch"])
    return last_epoch >= epochs


def parse_best_epoch(run_dir: Path) -> int | None:
    rows = read_train_rows(run_dir / "train_log.csv")
    best_epoch = None
    best_miou = -1.0
    for row in rows:
        raw = row["val_miou"]
        try:
            score = float(raw)
        except ValueError:
            continue
        if math.isnan(score):
            continue
        epoch = int(row["epoch"])
        if score > best_miou:
            best_miou = score
            best_epoch = epoch
    return best_epoch


def ordered_presets(args: argparse.Namespace) -> list[str]:
    selected = set(args.presets)
    return [name for name in sorted(ABLATION_PRESETS.keys()) if name in selected]


def resolve_run_name(preset_name: str, args: argparse.Namespace) -> str:
    suffix = args.run_name_suffix or ""
    return f"{ABLATION_PRESETS[preset_name].run_name}{suffix}"


def resolve_run_dir(preset_name: str, args: argparse.Namespace) -> Path:
    return PROJECT_ROOT / "runs" / resolve_run_name(preset_name, args)


def report_suffix(args: argparse.Namespace) -> str:
    return f"_{args.report_tag}" if args.report_tag else ""


def clean_partial_run(run_dir: Path) -> None:
    for filename in ["best.pt", "last.pt", "train_log.csv", "train_stdout.log", "train_stderr.log", "eval_validation.json", "training_curves.png"]:
        path = run_dir / filename
        if path.exists():
            path.unlink()
    vis_dir = run_dir / "vis_binary"
    if vis_dir.exists():
        shutil.rmtree(vis_dir)


def evaluate_run(
    run_dir: Path,
    *,
    data_root: Path,
    image_size: tuple[int, int],
    eval_device: str,
    vis_device: str,
    num_samples: int,
    seed: int,
    task: str,
) -> None:
    checkpoint = run_dir / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing best checkpoint: {checkpoint}")

    run_command(
        [
            sys.executable,
            "tools/evaluate.py",
            "--task",
            task,
            "--checkpoint",
            str(checkpoint),
            "--model-family",
            "auto",
            "--model-variant",
            "auto",
            "--data-root",
            str(data_root),
            "--split",
            "validation",
            "--batch-size",
            "4",
            "--image-size",
            str(image_size[0]),
            str(image_size[1]),
            "--device",
            eval_device,
        ]
    )

    title = f"{run_dir.name} Training Curves"
    run_command(
        [
            sys.executable,
            "tools/plot_training_curves.py",
            "--log",
            str(run_dir / "train_log.csv"),
            "--output",
            str(run_dir / "training_curves.png"),
            "--title",
            title,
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
            str(data_root),
            "--split",
            "test",
            "--task",
            task,
            "--image-size",
            str(image_size[0]),
            str(image_size[1]),
            "--device",
            vis_device,
            "--num-samples",
            str(num_samples),
            "--seed",
            str(seed),
            "--save-dir",
            str(run_dir / "vis_binary"),
        ]
    )


def load_result(preset_name: str, args: argparse.Namespace) -> dict[str, object] | None:
    preset = ABLATION_PRESETS[preset_name]
    run_dir = resolve_run_dir(preset_name, args)
    eval_path = run_dir / "eval_validation.json"
    if not eval_path.exists():
        return None

    metrics = json.loads(eval_path.read_text(encoding="utf-8"))
    ious = metrics["iou_per_class"]
    return {
        "preset": preset_name,
        "description": preset.description,
        "run_dir": run_dir,
        "miou": float(metrics["miou"]),
        "pixel_acc": float(metrics["pixel_acc"]),
        "iou_background": float(ious[0]),
        "iou_transparent": float(ious[1]),
        "best_epoch": parse_best_epoch(run_dir),
    }


def collect_results(args: argparse.Namespace) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for preset_name in ordered_presets(args):
        result = load_result(preset_name, args)
        if result is not None:
            results[preset_name] = result
    return results


def format_score(value: float) -> str:
    return f"{value:.6f}"


def format_delta(value: float) -> str:
    return f"{value:+.6f}"


def relative_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)).replace("/", "\\")


def previous_preset_name(preset_name: str, ordered: list[str]) -> str | None:
    index = ordered.index(preset_name)
    if index == 0:
        return None
    return ordered[index - 1]


def write_summary_csv(results: dict[str, dict[str, object]], args: argparse.Namespace) -> None:
    output_path = PROJECT_ROOT / "runs" / f"binary_ablation_summary{report_suffix(args)}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "preset",
                "description",
                "best_epoch",
                "miou",
                "pixel_acc",
                "iou_background",
                "iou_transparent",
                "run_dir",
            ]
        )
        for preset_name in ordered_presets(args):
            result = results.get(preset_name)
            if result is None:
                continue
            writer.writerow(
                [
                    preset_name,
                    result["description"],
                    result["best_epoch"],
                    format_score(result["miou"]),
                    format_score(result["pixel_acc"]),
                    format_score(result["iou_background"]),
                    format_score(result["iou_transparent"]),
                    relative_path(result["run_dir"]),
                ]
            )


def build_status_lists(results: dict[str, dict[str, object]], ordered: list[str]) -> tuple[list[str], list[str]]:
    completed = [name for name in ordered if name in results]
    pending = [name for name in ordered if name not in results]
    return completed, pending


def write_stage_markdown(results: dict[str, dict[str, object]], args: argparse.Namespace) -> None:
    ordered = ordered_presets(args)
    completed, pending = build_status_lists(results, ordered)
    baseline = results.get("A0")

    lines: list[str] = [
        f"# 二分类{args.report_tag or '消融实验'}阶段进度",
        "",
        "## 1. 当前进度",
        "",
        "已完成：",
        "",
    ]
    if completed:
        for preset_name in completed:
            lines.append(f"- {preset_name}：{ABLATION_PRESETS[preset_name].description}")
    else:
        lines.append("- 暂无")

    lines.extend(["", "待进行：", ""])
    if pending:
        for preset_name in pending:
            lines.append(f"- {preset_name}：{ABLATION_PRESETS[preset_name].description}")
    else:
        lines.append(f"- 无，{' / '.join(ordered)} 已全部完成")

    lines.extend(["", "## 2. 当前结果汇总", ""])
    lines.append("| 模型 | 说明 | Best Epoch | mIoU | Pixel Acc | IoU(background) | IoU(transparent) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for preset_name in ordered:
        result = results.get(preset_name)
        if result is None:
            continue
        best_epoch = result["best_epoch"] if result["best_epoch"] is not None else "-"
        lines.append(
            "| {preset} | {desc} | {best_epoch} | {miou} | {pixel_acc} | {iou_bg} | {iou_tp} |".format(
                preset=preset_name,
                desc=result["description"],
                best_epoch=best_epoch,
                miou=format_score(result["miou"]),
                pixel_acc=format_score(result["pixel_acc"]),
                iou_bg=format_score(result["iou_background"]),
                iou_tp=format_score(result["iou_transparent"]),
            )
        )

    if baseline is not None and len(results) > 1:
        lines.extend(["", "## 3. 相对 A0 的提升幅度", ""])
        lines.append("| 模型 | ΔmIoU | ΔPixel Acc | ΔIoU(background) | ΔIoU(transparent) |")
        lines.append("|---|---:|---:|---:|---:|")
        for preset_name in ordered:
            result = results.get(preset_name)
            if result is None or preset_name == "A0":
                continue
            lines.append(
                "| {preset} | {d_miou} | {d_pa} | {d_bg} | {d_tp} |".format(
                    preset=preset_name,
                    d_miou=format_delta(result["miou"] - baseline["miou"]),
                    d_pa=format_delta(result["pixel_acc"] - baseline["pixel_acc"]),
                    d_bg=format_delta(result["iou_background"] - baseline["iou_background"]),
                    d_tp=format_delta(result["iou_transparent"] - baseline["iou_transparent"]),
                )
            )

    if len(results) > 1:
        lines.extend(["", "## 4. 相邻模块增量效果", ""])
        lines.append("| 模型 | 对比对象 | ΔmIoU | ΔPixel Acc | ΔIoU(background) | ΔIoU(transparent) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for preset_name in ordered:
            result = results.get(preset_name)
            prev_name = previous_preset_name(preset_name, ordered)
            prev_result = results.get(prev_name) if prev_name is not None else None
            if result is None or prev_result is None:
                continue
            lines.append(
                "| {preset} | {prev_name} | {d_miou} | {d_pa} | {d_bg} | {d_tp} |".format(
                    preset=preset_name,
                    prev_name=prev_name,
                    d_miou=format_delta(result["miou"] - prev_result["miou"]),
                    d_pa=format_delta(result["pixel_acc"] - prev_result["pixel_acc"]),
                    d_bg=format_delta(result["iou_background"] - prev_result["iou_background"]),
                    d_tp=format_delta(result["iou_transparent"] - prev_result["iou_transparent"]),
                )
            )

    lines.extend(
        [
            "",
            "## 5. 当前阶段结论",
            "",
        ]
    )
    if baseline is None:
        lines.append("1. 当前尚未形成可比结论，需至少完成 A0 基线和一个改进项。")
    else:
        ranked = sorted(results.values(), key=lambda item: item["iou_transparent"], reverse=True)
        best_trans = ranked[0]
        lines.append(
            f"1. 当前透明类 IoU 最好的模型是 `{best_trans['preset']}`，达到 `{format_score(best_trans['iou_transparent'])}`。"
        )
        if "A1" in results and "A0" in results:
            delta = results["A1"]["iou_transparent"] - baseline["iou_transparent"]
            lines.append(
                f"2. `A1` 相比基线 `A0` 的透明类 IoU 提升 `{format_delta(delta)}`，说明浅层高分辨率融合是有效改进。"
            )
        if "A2" in results:
            base_name = previous_preset_name("A2", ordered) or "A0"
            delta = results["A2"]["iou_transparent"] - results[base_name]["iou_transparent"]
            lines.append(
                f"3. `A2` 相比 `{base_name}` 的透明类 IoU 变化为 `{format_delta(delta)}`，可直接反映 Coordinate Attention 的贡献。"
            )
        if "A3" in results:
            base_name = previous_preset_name("A3", ordered) or "A0"
            delta = results["A3"]["iou_transparent"] - results[base_name]["iou_transparent"]
            lines.append(
                f"4. `A3` 相比 `{base_name}` 的透明类 IoU 变化为 `{format_delta(delta)}`，用于验证边界分支的价值。"
            )
        if "A4" in results:
            base_name = previous_preset_name("A4", ordered) or "A0"
            delta = results["A4"]["iou_transparent"] - results[base_name]["iou_transparent"]
            lines.append(
                f"5. `A4` 相比 `{base_name}` 的透明类 IoU 变化为 `{format_delta(delta)}`，用于验证 Dice + 边界监督组合损失的价值。"
            )

    lines.extend(
        [
            "",
            "## 6. 当前实验设置",
            "",
            f"- 任务：{args.task}",
            f"- 数据集：`{args.data_root}`",
            f"- 输入尺寸：`{tuple(args.image_size)}`",
            f"- epoch：`{args.epochs}`",
            f"- batch size：`{args.batch_size}`",
            f"- num_workers：`{args.num_workers}`",
            f"- device：`{args.device}`",
            f"- 验证频率：每 `{args.val_every}` 轮验证一次",
            "",
            "## 7. 结果文件位置",
            "",
        ]
    )
    for preset_name in sorted(ABLATION_PRESETS.keys()):
        if preset_name not in ordered:
            continue
        result = results.get(preset_name)
        if result is None:
            continue
        run_dir = result["run_dir"]
        lines.extend(
            [
                f"### {preset_name}",
                "",
                f"- 目录：`{relative_path(run_dir)}`",
                f"- 评估：`{relative_path(run_dir / 'eval_validation.json')}`",
                f"- 曲线：`{relative_path(run_dir / 'training_curves.png')}`",
                f"- 测试图：`{relative_path(run_dir / 'vis_binary')}`",
                "",
            ]
        )

    stage_path = PROJECT_ROOT / f"二分类{args.report_tag or '消融实验'}阶段进度.md"
    stage_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_final_markdown(results: dict[str, dict[str, object]], args: argparse.Namespace) -> None:
    expected = ordered_presets(args)
    if any(name not in results for name in expected):
        return

    baseline = results["A0"]
    ranked = sorted(results.values(), key=lambda item: item["iou_transparent"], reverse=True)
    best_trans = ranked[0]
    best_miou = max(results.values(), key=lambda item: item["miou"])

    lines: list[str] = [
        f"# 二分类{args.report_tag or '消融'}最终结果",
        "",
        "## 1. 实验说明",
        "",
        f"- 日期：{date.today().isoformat()}",
        f"- 数据集：`{args.data_root}`",
        "- 任务：二分类透明区域分割",
        f"- 输入尺寸：`{tuple(args.image_size)}`",
        f"- epoch：`{args.epochs}`",
        f"- batch size：`{args.batch_size}`",
        f"- num_workers：`{args.num_workers}`",
        f"- device：`{args.device}`",
        "",
        "## 2. 最终结果汇总",
        "",
        "| 模型 | 说明 | Best Epoch | mIoU | Pixel Acc | IoU(background) | IoU(transparent) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for preset_name in expected:
        result = results[preset_name]
        best_epoch = result["best_epoch"] if result["best_epoch"] is not None else "-"
        lines.append(
            "| {preset} | {desc} | {best_epoch} | {miou} | {pixel_acc} | {iou_bg} | {iou_tp} |".format(
                preset=preset_name,
                desc=result["description"],
                best_epoch=best_epoch,
                miou=format_score(result["miou"]),
                pixel_acc=format_score(result["pixel_acc"]),
                iou_bg=format_score(result["iou_background"]),
                iou_tp=format_score(result["iou_transparent"]),
            )
        )

    lines.extend(
        [
            "",
            "## 3. 相对 A0 的提升幅度",
            "",
            "| 模型 | ΔmIoU | ΔPixel Acc | ΔIoU(background) | ΔIoU(transparent) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for preset_name in expected[1:]:
        result = results[preset_name]
        lines.append(
            "| {preset} | {d_miou} | {d_pa} | {d_bg} | {d_tp} |".format(
                preset=preset_name,
                d_miou=format_delta(result["miou"] - baseline["miou"]),
                d_pa=format_delta(result["pixel_acc"] - baseline["pixel_acc"]),
                d_bg=format_delta(result["iou_background"] - baseline["iou_background"]),
                d_tp=format_delta(result["iou_transparent"] - baseline["iou_transparent"]),
            )
        )

    lines.extend(
        [
            "",
            "## 4. 相邻模块增量效果",
            "",
            "| 模型 | 对比对象 | ΔmIoU | ΔPixel Acc | ΔIoU(background) | ΔIoU(transparent) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for preset_name in expected[1:]:
        result = results[preset_name]
        prev_name = previous_preset_name(preset_name, expected)
        prev_result = results[prev_name]
        lines.append(
            "| {preset} | {prev_name} | {d_miou} | {d_pa} | {d_bg} | {d_tp} |".format(
                preset=preset_name,
                prev_name=prev_name,
                d_miou=format_delta(result["miou"] - prev_result["miou"]),
                d_pa=format_delta(result["pixel_acc"] - prev_result["pixel_acc"]),
                d_bg=format_delta(result["iou_background"] - prev_result["iou_background"]),
                d_tp=format_delta(result["iou_transparent"] - prev_result["iou_transparent"]),
            )
        )

    lines.extend(
        [
            "",
            "## 5. 关键结论",
            "",
            f"1. 最优透明类 IoU 来自 `{best_trans['preset']}`，达到 `{format_score(best_trans['iou_transparent'])}`。",
            f"2. 最优整体 mIoU 来自 `{best_miou['preset']}`，达到 `{format_score(best_miou['miou'])}`。",
            f"3. 完整模型 `A4` 相比基线 `A0` 的透明类 IoU 提升 `{format_delta(results['A4']['iou_transparent'] - baseline['iou_transparent'])}`。" if "A4" in results and "A0" in results else "3. 当前未包含 A4 或 A0，需结合主消融结果解释。",
            "4. 这一组结果可以直接作为论文与答辩中的重点复核结果。",
            "",
            "## 6. 结果文件位置",
            "",
        ]
    )
    for preset_name in expected:
        run_dir = results[preset_name]["run_dir"]
        lines.extend(
            [
                f"### {preset_name}",
                "",
                f"- 目录：`{relative_path(run_dir)}`",
                f"- 最佳权重：`{relative_path(run_dir / 'best.pt')}`",
                f"- 评估：`{relative_path(run_dir / 'eval_validation.json')}`",
                f"- 曲线：`{relative_path(run_dir / 'training_curves.png')}`",
                f"- 测试图：`{relative_path(run_dir / 'vis_binary')}`",
                "",
            ]
        )

    final_path = PROJECT_ROOT / f"二分类{args.report_tag or '消融'}最终结果.md"
    final_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def update_documents(args: argparse.Namespace) -> None:
    results = collect_results(args)
    write_summary_csv(results, args)
    write_stage_markdown(results, args)
    write_final_markdown(results, args)


def train_and_postprocess(preset_name: str, args: argparse.Namespace) -> None:
    run_dir = resolve_run_dir(preset_name, args)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_checkpoint = run_dir / "last.pt"

    if is_complete(run_dir, args.epochs) and not args.force_retrain:
        print(f"skip train for {preset_name}: existing train_log already reached {args.epochs} epochs", flush=True)
    elif args.force_retrain:
        clean_partial_run(run_dir)
        run_command(
            [
                sys.executable,
                "tools/train.py",
                "--preset",
                preset_name,
                "--task",
                args.task,
                "--data-root",
                str(args.data_root),
                "--run-name",
                resolve_run_name(preset_name, args),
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
            ],
            stdout_path=run_dir / "train_stdout.log",
            stderr_path=run_dir / "train_stderr.log",
        )
    elif last_checkpoint.exists():
        run_command(
            [
                sys.executable,
                "tools/train.py",
                "--resume",
                str(last_checkpoint),
                "--epochs",
                str(args.epochs),
                "--device",
                args.device,
            ],
            stdout_path=run_dir / "train_stdout.log",
            stderr_path=run_dir / "train_stderr.log",
        )
    else:
        clean_partial_run(run_dir)
        run_command(
            [
                sys.executable,
                "tools/train.py",
                "--preset",
                preset_name,
                "--task",
                args.task,
                "--data-root",
                str(args.data_root),
                "--run-name",
                resolve_run_name(preset_name, args),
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
            ],
            stdout_path=run_dir / "train_stdout.log",
            stderr_path=run_dir / "train_stderr.log",
        )

    evaluate_run(
        run_dir,
        data_root=args.data_root,
        image_size=tuple(args.image_size),
        eval_device=args.eval_device,
        vis_device=args.vis_device,
        num_samples=args.num_samples,
        seed=args.seed,
        task=args.task,
    )
    update_documents(args)


def main() -> None:
    args = parse_args()
    update_documents(args)
    for preset_name in args.presets:
        train_and_postprocess(preset_name, args)


if __name__ == "__main__":
    main()
