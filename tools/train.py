from __future__ import annotations

import argparse
import csv
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from transparent_obstacle_perception.ablation import ABLATION_PRESETS
from transparent_obstacle_perception.config import ProjectConfig, RuntimeConfig
from transparent_obstacle_perception.data import Trans10KDataset, collate_batch, seed_everything
from transparent_obstacle_perception.inference import build_inference_model
from transparent_obstacle_perception.losses import TransparentSegLoss
from transparent_obstacle_perception.metrics import SegmentationMeter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transparent obstacle segmentation model.")
    parser.add_argument("--preset", choices=sorted(ABLATION_PRESETS.keys()), default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from a last.pt checkpoint.")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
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
        default="mobile_trans_segnet",
    )
    parser.add_argument("--model-variant", choices=["full", "fusion", "fusion_ca", "fusion_ca_edge", "fusion_edge_aux", "fusion_detail", "fusion_guided_detail"], default="full")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=None)
    parser.add_argument("--edge-weight", type=float, default=None)
    parser.add_argument("--edge-radius", type=int, default=None)
    parser.add_argument("--boundary-weight", type=float, default=None)
    parser.add_argument("--sobel-boundary-weight", type=float, default=None)
    parser.add_argument("--lovasz-weight", type=float, default=None)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=(512, 512))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--val-every", type=int, default=1, help="Run full validation every N epochs.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision training.")
    return parser.parse_args()


def make_loader(cfg: ProjectConfig, split: str, task: str, augment: bool, batch_size: int) -> DataLoader:
    dataset = Trans10KDataset(
        data_root=cfg.data_root,
        split=split,
        task=task,
        image_size=cfg.image_size,
        augment=augment,
        edge_radius=cfg.edge_radius,
    )
    loader_kwargs = {}
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
        **loader_kwargs,
    )


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu")


def resolve_project_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    if path.is_absolute():
        return path
    cwd_candidate = path.resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (PROJECT_ROOT / path).resolve()


def resolve_resume_args(args: argparse.Namespace, checkpoint: dict[str, Any]) -> None:
    resume_config = checkpoint.get("config", {})

    args.task = str(resume_config.get("task", args.task))
    args.model_family = str(checkpoint.get("model_family", resume_config.get("model_family", args.model_family)))
    args.model_variant = str(checkpoint.get("model_variant", resume_config.get("model_variant", args.model_variant)))

    resume_data_root = resume_config.get("data_root")
    if resume_data_root:
        args.data_root = Path(resume_data_root)

    resume_image_size = resume_config.get("image_size")
    if resume_image_size:
        args.image_size = [int(resume_image_size[0]), int(resume_image_size[1])]

    args.batch_size = int(resume_config.get("batch_size", args.batch_size))
    args.num_workers = int(resume_config.get("num_workers", args.num_workers))
    args.lr = float(resume_config.get("lr", args.lr))
    args.weight_decay = float(resume_config.get("weight_decay", args.weight_decay))
    args.seed = int(resume_config.get("seed", args.seed))
    args.val_every = int(resume_config.get("val_every", args.val_every))
    args.run_name = args.resume.parent.name

    if args.dice_weight is None and "dice_weight" in checkpoint:
        args.dice_weight = float(checkpoint["dice_weight"])
    elif args.dice_weight is None and "dice_weight" in resume_config and resume_config["dice_weight"] is not None:
        args.dice_weight = float(resume_config["dice_weight"])

    if args.edge_weight is None and "edge_weight" in checkpoint:
        args.edge_weight = float(checkpoint["edge_weight"])
    elif args.edge_weight is None and "edge_weight" in resume_config and resume_config["edge_weight"] is not None:
        args.edge_weight = float(resume_config["edge_weight"])

    if args.edge_radius is None and "edge_radius" in checkpoint:
        args.edge_radius = int(checkpoint["edge_radius"])
    elif args.edge_radius is None and "edge_radius" in resume_config and resume_config["edge_radius"] is not None:
        args.edge_radius = int(resume_config["edge_radius"])

    if args.boundary_weight is None and "boundary_weight" in checkpoint:
        args.boundary_weight = float(checkpoint["boundary_weight"])
    elif args.boundary_weight is None and "boundary_weight" in resume_config and resume_config["boundary_weight"] is not None:
        args.boundary_weight = float(resume_config["boundary_weight"])

    if args.sobel_boundary_weight is None and "sobel_boundary_weight" in checkpoint:
        args.sobel_boundary_weight = float(checkpoint["sobel_boundary_weight"])
    elif (
        args.sobel_boundary_weight is None
        and "sobel_boundary_weight" in resume_config
        and resume_config["sobel_boundary_weight"] is not None
    ):
        args.sobel_boundary_weight = float(resume_config["sobel_boundary_weight"])

    if args.lovasz_weight is None and "lovasz_weight" in checkpoint:
        args.lovasz_weight = float(checkpoint["lovasz_weight"])
    elif args.lovasz_weight is None and "lovasz_weight" in resume_config and resume_config["lovasz_weight"] is not None:
        args.lovasz_weight = float(resume_config["lovasz_weight"])

    if args.pos_weight is None and "pos_weight" in checkpoint:
        args.pos_weight = float(checkpoint["pos_weight"])
    elif args.pos_weight is None and "pos_weight" in resume_config and resume_config["pos_weight"] is not None:
        args.pos_weight = float(resume_config["pos_weight"])


def read_log_rows(log_path: Path) -> list[dict[str, str]]:
    if not log_path.exists():
        return []
    with log_path.open("r", encoding="utf-8", newline="") as fp:
        return [row for row in csv.DictReader(fp)]


def best_miou_from_rows(rows: list[dict[str, str]]) -> float:
    best = -1.0
    for row in rows:
        try:
            score = float(row["val_miou"])
        except (KeyError, ValueError):
            continue
        if score == score and score > best:
            best = score
    return best


def prepare_log_writer(log_path: Path, start_epoch: int) -> tuple[Any, csv.writer]:
    existing_rows = read_log_rows(log_path)
    kept_rows = []
    for row in existing_rows:
        try:
            epoch = int(row["epoch"])
        except (KeyError, ValueError):
            continue
        if epoch <= start_epoch:
            kept_rows.append(row)

    with log_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["epoch", "train_loss", "val_miou", "pixel_acc"])
        for row in kept_rows:
            writer.writerow([row["epoch"], row["train_loss"], row["val_miou"], row["pixel_acc"]])

    fp = log_path.open("a", newline="", encoding="utf-8")
    return fp, csv.writer(fp)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    *,
    start_epoch: int = 0,
    base_lrs: list[float] | None = None,
) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    if start_epoch <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    if base_lrs is None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["initial_lr"] = base_lr
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, last_epoch=start_epoch - 1)


def main() -> None:
    args = parse_args()
    args.resume = resolve_project_path(args.resume)
    if args.preset is not None:
        preset = ABLATION_PRESETS[args.preset]
        args.model_family = preset.model_family
        args.model_variant = preset.model_variant
        args.dice_weight = preset.dice_weight
        args.edge_weight = preset.edge_weight
        if args.run_name is None:
            args.run_name = preset.run_name

    resume_checkpoint = None
    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_checkpoint = load_checkpoint(args.resume)
        resolve_resume_args(args, resume_checkpoint)

    args.data_root = resolve_project_path(args.data_root)

    default_cfg = ProjectConfig()
    cfg = ProjectConfig(
        data_root=args.data_root or ProjectConfig().data_root,
        image_size=tuple(args.image_size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        edge_weight=default_cfg.edge_weight if args.edge_weight is None else args.edge_weight,
        edge_radius=default_cfg.edge_radius if args.edge_radius is None else args.edge_radius,
        boundary_weight=default_cfg.boundary_weight if args.boundary_weight is None else args.boundary_weight,
        sobel_boundary_weight=default_cfg.sobel_boundary_weight if args.sobel_boundary_weight is None else args.sobel_boundary_weight,
        dice_weight=default_cfg.dice_weight if args.dice_weight is None else args.dice_weight,
        lovasz_weight=default_cfg.lovasz_weight if args.lovasz_weight is None else args.lovasz_weight,
        pos_weight=default_cfg.pos_weight if args.pos_weight is None else args.pos_weight,
        seed=args.seed,
    )
    seed_everything(cfg.seed)

    runtime = RuntimeConfig(task=args.task, device=args.device)
    device = torch.device(runtime.device if torch.cuda.is_available() and runtime.device.startswith("cuda") else "cpu")
    bundle = build_inference_model(
        family=args.model_family,
        variant=args.model_variant,
        checkpoint=None,
        device=device,
        task=args.task,
        use_pretrained_backbone=True,
    )
    model = bundle.model
    criterion = TransparentSegLoss(
        task=args.task,
        edge_weight=cfg.edge_weight,
        boundary_weight=cfg.boundary_weight,
        sobel_boundary_weight=cfg.sobel_boundary_weight,
        dice_weight=cfg.dice_weight,
        lovasz_weight=cfg.lovasz_weight,
        pos_weight=cfg.pos_weight,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = GradScaler(enabled=amp_enabled)

    train_loader = make_loader(cfg, "train", args.task, augment=True, batch_size=cfg.batch_size)
    val_loader = make_loader(cfg, "validation", args.task, augment=False, batch_size=max(1, cfg.batch_size // 2))

    run_dir = cfg.resolve_run_dir(args.task, run_name=args.run_name)
    best_path = run_dir / "best.pt"
    log_path = run_dir / "train_log.csv"

    start_epoch = 0
    best_miou = -1.0
    checkpoint_base_lrs = [cfg.lr for _ in optimizer.param_groups]
    saved_total_epochs = None

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model"])
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        if "best_miou" in resume_checkpoint:
            best_miou = float(resume_checkpoint["best_miou"])
        checkpoint_base_lrs = list(resume_checkpoint.get("base_lrs", checkpoint_base_lrs))
        saved_total_epochs = resume_checkpoint.get("config", {}).get("epochs")

    scheduler_state = resume_checkpoint.get("scheduler") if resume_checkpoint is not None else None
    if scheduler_state is not None and saved_total_epochs == cfg.epochs:
        scheduler = build_scheduler(optimizer, cfg.epochs)
        scheduler.load_state_dict(scheduler_state)
    else:
        scheduler = build_scheduler(
            optimizer,
            cfg.epochs,
            start_epoch=start_epoch,
            base_lrs=checkpoint_base_lrs,
        )

    if resume_checkpoint is not None and amp_enabled and resume_checkpoint.get("scaler") is not None:
        scaler.load_state_dict(resume_checkpoint["scaler"])

    existing_rows = read_log_rows(log_path)
    if best_miou < 0.0:
        best_miou = best_miou_from_rows(existing_rows)

    if start_epoch >= cfg.epochs:
        print(f"resume checkpoint already reached epoch {start_epoch}, target epochs={cfg.epochs}; nothing to do.")
        print(f"best checkpoint: {best_path}")
        return

    fp, writer = prepare_log_writer(log_path, start_epoch)
    with fp:
        for epoch in range(start_epoch + 1, cfg.epochs + 1):
            model.train()
            running_loss = 0.0
            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
            for batch in progress:
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)
                edges = batch["edge"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                autocast_context = autocast(enabled=amp_enabled) if amp_enabled else nullcontext()
                with autocast_context:
                    outputs = model(images)
                    loss_output = criterion(outputs, masks, edges)

                if amp_enabled:
                    scaler.scale(loss_output.total).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss_output.total.backward()
                    optimizer.step()

                running_loss += loss_output.items["loss"]
                progress.set_postfix(loss=f"{loss_output.items['loss']:.4f}")

            scheduler.step()
            avg_train_loss = running_loss / max(len(train_loader), 1)

            should_validate = (epoch % max(args.val_every, 1) == 0) or (epoch == cfg.epochs)
            val_miou = None
            pixel_acc = None
            if should_validate:
                model.eval()
                meter = SegmentationMeter(num_classes=2 if args.task == "binary" else cfg.num_classes)
                with torch.no_grad():
                    for batch in val_loader:
                        images = batch["image"].to(device, non_blocking=True)
                        masks = batch["mask"].to(device, non_blocking=True)
                        outputs = model(images)
                        meter.update(outputs["logits"], masks, threshold=cfg.binary_threshold)

                summary = meter.summary()
                val_miou = float(summary["miou"][0])
                pixel_acc = float(summary["pixel_acc"][0])
                writer.writerow([epoch, f"{avg_train_loss:.6f}", f"{val_miou:.6f}", f"{pixel_acc:.6f}"])
                if val_miou > best_miou:
                    best_miou = val_miou
                    checkpoint = {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict() if amp_enabled else None,
                        "config": vars(args),
                        "model_family": args.model_family,
                        "model_variant": args.model_variant,
                        "dice_weight": cfg.dice_weight,
                        "edge_weight": cfg.edge_weight,
                        "edge_radius": cfg.edge_radius,
                        "boundary_weight": cfg.boundary_weight,
                        "sobel_boundary_weight": cfg.sobel_boundary_weight,
                        "lovasz_weight": cfg.lovasz_weight,
                        "pos_weight": cfg.pos_weight,
                        "best_miou": best_miou,
                        "base_lrs": scheduler.base_lrs,
                    }
                    torch.save(checkpoint, best_path)
                print(f"epoch={epoch} train_loss={avg_train_loss:.4f} val_miou={val_miou:.4f} pixel_acc={pixel_acc:.4f}")
            else:
                writer.writerow([epoch, f"{avg_train_loss:.6f}", "nan", "nan"])
                print(f"epoch={epoch} train_loss={avg_train_loss:.4f} val_skipped=true")

            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if amp_enabled else None,
                "config": vars(args),
                "model_family": args.model_family,
                "model_variant": args.model_variant,
                "dice_weight": cfg.dice_weight,
                "edge_weight": cfg.edge_weight,
                "edge_radius": cfg.edge_radius,
                "boundary_weight": cfg.boundary_weight,
                "sobel_boundary_weight": cfg.sobel_boundary_weight,
                "lovasz_weight": cfg.lovasz_weight,
                "pos_weight": cfg.pos_weight,
                "best_miou": best_miou,
                "base_lrs": scheduler.base_lrs,
            }
            torch.save(checkpoint, run_dir / "last.pt")

            fp.flush()

    print(f"model_family={args.model_family}")
    print(f"model_variant={args.model_variant}")
    print(f"dice_weight={cfg.dice_weight}")
    print(f"edge_weight={cfg.edge_weight}")
    print(f"edge_radius={cfg.edge_radius}")
    print(f"boundary_weight={cfg.boundary_weight}")
    print(f"sobel_boundary_weight={cfg.sobel_boundary_weight}")
    print(f"lovasz_weight={cfg.lovasz_weight}")
    print(f"pos_weight={cfg.pos_weight}")
    print(f"amp_enabled={amp_enabled}")
    if args.resume is not None:
        print(f"resumed from: {args.resume}")
        print(f"start_epoch={start_epoch}")
    print(f"best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
