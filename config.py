"""集中配置 — MoCo v3 + SimCLR + Supervised"""

from pathlib import Path
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # === 路径 ===
    data_dir: Path = Path(__file__).resolve().parent.parent / "mvtec_anomaly_detection"
    output_dir: Path = Path(__file__).resolve().parent / "output"

    # === 数据 ===
    categories: Tuple[str, ...] = ("bottle", "cable", "metal_nut", "capsule", "tile", "hazelnut")
    image_size: int = 224

    # === 训练 ===
    batch_size: int = 32
    epochs: int = 300
    lr: float = 1.5e-4
    weight_decay: float = 0.1
    warmup_epochs: int = 10
    seed: int = 42
    amp: bool = True

    # === MoCo v3 ===
    moco_momentum_start: float = 0.996
    moco_momentum_end: float = 1.0
    moco_temperature: float = 0.2
    moco_proj_dim: int = 256
    moco_proj_hidden: int = 4096
    moco_pred_hidden: int = 4096

    # === SimCLR ===
    simclr_proj_dim: int = 128
    simclr_proj_hidden: int = 512
    simclr_temperature: float = 0.5

    # === KNN ===
    k: int = 5

    # === 有监督 ===
    sup_epochs: int = 50
    sup_lr: float = 1e-3

    # === 系统 ===
    num_workers: int = 2

    def __post_init__(self):
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.feature_dir = self.output_dir / "features"
        self.result_dir = self.output_dir / "results"
        self.figure_dir = self.output_dir / "figures"
        for d in [self.checkpoint_dir, self.feature_dir, self.result_dir, self.figure_dir]:
            d.mkdir(parents=True, exist_ok=True)

    # === 路径工具 ===
    def moco_checkpoint(self, cat: str) -> Path:
        return self.checkpoint_dir / f"{cat}_moco_v3.pth"

    def simclr_checkpoint(self, cat: str) -> Path:
        return self.checkpoint_dir / f"{cat}_simclr.pth"

    def sup_checkpoint(self, cat: str) -> Path:
        return self.checkpoint_dir / f"{cat}_supervised.pth"

    def feature_path(self, cat: str, method: str) -> Path:
        return self.feature_dir / f"{cat}_{method}_features.npy"

    def label_path(self, cat: str) -> Path:
        return self.feature_dir / f"{cat}_test_labels.npy"

    def type_path(self, cat: str) -> Path:
        return self.feature_dir / f"{cat}_test_types.npy"


cfg = Config()
