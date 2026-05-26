from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_edge_target(mask: np.ndarray, dilate_radius: int = 0) -> np.ndarray:
    edge = np.zeros_like(mask, dtype=np.uint8)
    edge[1:, :] |= mask[1:, :] != mask[:-1, :]
    edge[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    if dilate_radius > 0:
        padded = np.pad(edge, ((dilate_radius, dilate_radius), (dilate_radius, dilate_radius)), mode="constant")
        dilated = np.zeros_like(edge, dtype=np.uint8)
        for dy in range(2 * dilate_radius + 1):
            for dx in range(2 * dilate_radius + 1):
                dilated |= padded[dy : dy + edge.shape[0], dx : dx + edge.shape[1]]
        edge = dilated
    return edge.astype(np.float32)


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=image.dtype).view(3, 1, 1)
    return (image - mean) / std


@dataclass
class SampleRecord:
    image_path: Path
    mask_path: Path


class Trans10KDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        task: str = "binary",
        image_size: Tuple[int, int] = (512, 512),
        augment: bool = False,
        edge_radius: int = 0,
    ) -> None:
        super().__init__()
        if task not in {"binary", "multiclass"}:
            raise ValueError(f"Unsupported task: {task}")

        self.data_root = Path(data_root)
        self.split = split
        self.task = task
        self.image_size = image_size
        self.augment = augment
        self.edge_radius = max(0, int(edge_radius))
        self.color_jitter = ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02)

        image_dir = self.data_root / split / "images"
        mask_dir = self.data_root / split / "masks_12"
        if not image_dir.exists() or not mask_dir.exists():
            raise FileNotFoundError(f"Dataset split not found: {image_dir} / {mask_dir}")

        image_files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        self.records: List[SampleRecord] = []
        for image_path in image_files:
            candidates = [
                mask_dir / f"{image_path.stem}_mask.png",
                mask_dir / f"{image_path.stem}.png",
            ]
            mask_path = next((p for p in candidates if p.exists()), None)
            if mask_path is not None:
                self.records.append(SampleRecord(image_path=image_path, mask_path=mask_path))

        if not self.records:
            raise RuntimeError(f"No image/mask pairs found in {image_dir}")

    def __len__(self) -> int:
        return len(self.records)

    def _load_pair(self, record: SampleRecord) -> Tuple[Image.Image, Image.Image]:
        image = Image.open(record.image_path).convert("RGB")
        mask = Image.open(record.mask_path)
        return image, mask

    def _apply_transforms(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        image = image.resize(self.image_size[::-1], Image.BILINEAR)
        mask = mask.resize(self.image_size[::-1], Image.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.3:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            if random.random() < 0.7:
                image = self.color_jitter(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = normalize_image(image_tensor)

        mask_np = np.array(mask, dtype=np.int64)
        if mask_np.ndim == 3:
            mask_np = mask_np[:, :, 0]
        if self.task == "binary":
            mask_np = (mask_np > 0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
        else:
            mask_tensor = torch.from_numpy(mask_np.astype(np.int64))

        return image_tensor, mask_tensor

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[index]
        image, mask = self._load_pair(record)
        image_tensor, mask_tensor = self._apply_transforms(image, mask)

        if self.task == "binary":
            edge_target = build_edge_target(mask_tensor.squeeze(0).numpy(), dilate_radius=self.edge_radius)
            edge_tensor = torch.from_numpy(edge_target).unsqueeze(0)
        else:
            edge_target = build_edge_target(mask_tensor.numpy(), dilate_radius=self.edge_radius)
            edge_tensor = torch.from_numpy(edge_target).unsqueeze(0)

        return {
            "image": image_tensor.float(),
            "mask": mask_tensor.float() if self.task == "binary" else mask_tensor.long(),
            "edge": edge_tensor.float(),
            "index": torch.tensor(index, dtype=torch.long),
        }


def collate_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "edge": torch.stack([item["edge"] for item in batch], dim=0),
        "index": torch.stack([item["index"] for item in batch], dim=0),
    }
