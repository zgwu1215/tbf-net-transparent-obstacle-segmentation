"""Train the Table 2 models or evaluate a selected checkpoint."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import VARIANTS, build
from trans10k import batches, contour, dilate


def objective(prediction, target):
    if not isinstance(prediction, tuple):
        return F.binary_cross_entropy_with_logits(prediction, target)
    logits, edge_logits = prediction
    band = dilate(contour(target))
    weights = 1 + 2 * band
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    mask_loss = (weights * bce).sum() / weights.sum()
    return mask_loss + 0.05 * F.binary_cross_entropy_with_logits(edge_logits, band)


def counts(logits, target, boundaries):
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    pred = logits.sigmoid() > 0.5
    truth = target.bool()
    values = [(~pred & ~truth).sum(), (pred & ~truth).sum(),
              (~pred & truth).sum(), (pred & truth).sum()]
    if boundaries:
        p, g = contour(pred), contour(truth)
        values.extend([(p & dilate(g).bool()).sum(), p.sum(),
                       (g & dilate(p).bool()).sum(), g.sum()])
    return torch.stack(values)


@torch.inference_mode()
def evaluate(net, loader, device, boundaries=True):
    net.eval()
    total = torch.zeros(8 if boundaries else 4, dtype=torch.int64, device=device)
    for image, mask in loader:
        logits = net(image.to(device, non_blocking=True))
        total += counts(logits, mask.to(device, non_blocking=True), boundaries)
    tn, fp, fn, tp, *edges = total.tolist()
    fg = tp / (tp + fp + fn)
    iou = (fg + tn / (tn + fp + fn)) / 2
    if boundaries:
        mp, npred, mg, ngt = edges
        precision, recall = mp / max(1, npred), mg / max(1, ngt)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        print(f"FG IoU {fg:.4%}  mIoU {iou:.4%}  accuracy {(tp+tn)/(tp+tn+fp+fn):.4%}"
              f"  boundary F1 {f1:.4%}")
    return iou


def train(args, device):
    if args.checkpoint.exists():
        raise FileExistsError(f"Choose a new checkpoint path: {args.checkpoint}")
    args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
    net = build(args.variant, training=True).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    training = batches(args.data, "train", args.seed)
    validation = batches(args.data, "validation", args.seed)
    best = -1
    for epoch in range(1, 81):
        net.train()
        for image, mask in training:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(image.to(device)), mask.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        scheduler.step()
        if epoch % 2 == 0:
            score = evaluate(net, validation, device, boundaries=False)
            print(f"Epoch {epoch:2d}  validation mIoU {score:.5%}", flush=True)
            if score > best:
                best = score
                # The shallow edge predictor is not part of the inference graph.
                weights = {k: v.cpu() for k, v in net.state_dict().items()
                           if not k.startswith("edge_head.")}
                torch.save(weights, args.checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--data", type=Path, required=True, help="Trans10K_cls12 root")
    parser.add_argument("--variant", choices=VARIANTS, default="tbfnet")
    parser.add_argument("--seed", type=int, choices=(1572, 1582, 1592), default=1572)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    if args.checkpoint is None:
        folder = "checkpoints" if args.action == "evaluate" and args.variant == "tbfnet" else "runs"
        args.checkpoint = Path(folder) / f"{args.variant}_{args.seed}.pt"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.action == "train":
        train(args, device)
    else:
        net = build(args.variant)
        net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        evaluate(net.to(device), batches(args.data, args.split, args.seed), device)


if __name__ == "__main__":
    main()
