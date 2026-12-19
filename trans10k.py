"""Binary Trans10K-v2 input and boundary targets."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter, functional as TF


SIZES = {"train": 5000, "validation": 1000, "test": 4428}


def contour(mask):
    """Mark both pixels at each horizontal or vertical class transition."""
    edge = torch.zeros_like(mask, dtype=torch.bool)
    x = mask[..., 1:] != mask[..., :-1]
    y = mask[..., 1:, :] != mask[..., :-1, :]
    edge[..., :-1] |= x
    edge[..., 1:] |= x
    edge[..., :-1, :] |= y
    edge[..., 1:, :] |= y
    return edge


def dilate(edge):
    return F.max_pool2d(edge.float(), kernel_size=5, stride=1, padding=2)


class Trans10K(Dataset):
    def __init__(self, root, split):
        folder = Path(root) / split
        self.training = split == "train"
        self.jitter = ColorJitter(0.25, 0.25, 0.15, 0.02)
        self.samples = []
        for image in sorted((folder / "images").iterdir()):
            if image.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            mask = folder / "masks_12" / f"{image.stem}_mask.png"
            if not mask.is_file():
                mask = mask.with_name(f"{image.stem}.png")
            if not mask.is_file():
                raise FileNotFoundError(mask)
            self.samples.append((image, mask))
        if len(self.samples) != SIZES[split]:
            raise ValueError(f"{split}: expected {SIZES[split]} pairs, found {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as f:
            image = f.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
        with Image.open(mask_path) as f:
            mask = f.resize((384, 384), Image.Resampling.NEAREST)
        if self.training:
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < 0.3:
                image, mask = TF.vflip(image), TF.vflip(mask)
            if random.random() < 0.7:
                image = self.jitter(image)
        image = TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        labels = np.asarray(mask)
        if labels.ndim == 3:
            labels = labels[..., 0]
        return image, torch.from_numpy(labels > 0).float().unsqueeze(0)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def batches(root, split, seed):
    training = split == "train"
    generator = torch.Generator().manual_seed(seed if training else seed + 100000)
    batch_size = 2 if split == "test" else 4
    return DataLoader(Trans10K(root, split), batch_size=batch_size, shuffle=training,
                      num_workers=2, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=generator)
