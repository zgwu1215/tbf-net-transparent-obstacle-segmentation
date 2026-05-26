from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "Trans10K_cls12"
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "runs"
DEFAULT_LEGACY_BINARY_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "legacy_binary_best.pth"


@dataclass
class ProjectConfig:
    data_root: Path = DEFAULT_DATA_ROOT
    runs_root: Path = DEFAULT_RUNS_ROOT
    image_size: Tuple[int, int] = (512, 512)
    batch_size: int = 6
    num_workers: int = 0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    num_classes: int = 12
    edge_weight: float = 0.25
    edge_radius: int = 0
    boundary_weight: float = 0.0
    sobel_boundary_weight: float = 0.0
    dice_weight: float = 0.5
    lovasz_weight: float = 0.0
    pos_weight: float = 1.0
    binary_threshold: float = 0.5
    seed: int = 42
    class_names: Tuple[str, ...] = (
        "background",
        "cls_1",
        "cls_2",
        "cls_3",
        "cls_4",
        "cls_5",
        "cls_6",
        "cls_7",
        "cls_8",
        "transparent",
        "cls_10",
        "cls_11",
    )

    def resolve_run_dir(self, task: str, run_name: str | None = None) -> Path:
        run_dir = self.runs_root / (run_name or task)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir


@dataclass
class RuntimeConfig:
    task: str = "binary"
    checkpoint: Optional[Path] = None
    model_family: str = "auto"
    device: str = "cuda"
    use_pretrained_backbone: bool = True
    threshold: float = 0.5
    save_dir: Optional[Path] = None
    mixed_precision: bool = True
    export_onnx: Optional[Path] = None
    model_input_size: Tuple[int, int] = field(default_factory=lambda: (512, 512))
