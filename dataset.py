"""MVTec AD Dataset + 优化增强策略 (v2: 256px, industrial-appropriate aug)"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

import torchvision.transforms as T

from utils import imread_unicode


# ============================================================
# Industrial-friendly augmentations
# ============================================================
class GaussianBlur:
    """Gaussian blur with random sigma"""

    def __init__(self, kernel_size=23, sigma=(0.1, 2.0)):
        self.kernel_size = kernel_size
        self.sigma = sigma

    def __call__(self, img):
        sigma = random.uniform(*self.sigma)
        img_np = np.array(img)
        img_np = cv2.GaussianBlur(img_np, (self.kernel_size, self.kernel_size), sigma)
        return Image.fromarray(img_np)


class Solarize:
    """Random solarize — useful for contrastive learning"""

    def __init__(self, threshold=128, p=0.2):
        self.threshold = threshold
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img_np = np.array(img)
            img_np = np.where(img_np < self.threshold, img_np, 255 - img_np)
            return Image.fromarray(img_np)
        return img


# ============================================================
# Dataset
# ============================================================
class MVTecADDataset(Dataset):
    """MVTec AD 单个类别的数据集"""

    def __init__(self, data_dir: Path, category: str, mode: str = "train",
                 transform=None):
        self.data_dir = data_dir
        self.category = category
        self.mode = mode
        self.transform = transform
        self.paths = []
        self.labels = []
        self.defect_types = []

        cat_dir = data_dir / category
        if mode in ("train", "all"):
            train_dir = cat_dir / "train" / "good"
            if train_dir.is_dir():
                for p in sorted(train_dir.glob("*.png")):
                    self.paths.append(p)
                    self.labels.append(0)
                    self.defect_types.append("good")
        if mode in ("test", "all"):
            test_base = cat_dir / "test"
            if test_base.is_dir():
                for defect_dir in sorted(test_base.iterdir()):
                    if defect_dir.is_dir():
                        label = 0 if defect_dir.name == "good" else 1
                        for p in sorted(defect_dir.glob("*.png")):
                            self.paths.append(p)
                            self.labels.append(label)
                            self.defect_types.append(defect_dir.name)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = imread_unicode(str(self.paths[idx]))
        if img is None:
            raise RuntimeError(f"无法读取: {self.paths[idx]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return {
            "image": img,
            "label": self.labels[idx],
            "defect_type": self.defect_types[idx],
            "path": str(self.paths[idx]),
        }


# ============================================================
# MoCo v3 Augmentation (v2: 256px, industrial-friendly)
# ============================================================
class MoCoAugmentation:
    """MoCo v3 双视图增强 — 优化工业场景"""

    def __init__(self, image_size=256):
        self.image_size = image_size

        # view1: 较强增强
        self.base = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.3, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.1, 0.05)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomRotation(degrees=15),
            T.RandomApply([GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # view2: 弱增强
        self.base_view2 = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.3, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.1, 0.05)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.1),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, img):
        return self.base(img), self.base_view2(img)


# ============================================================
# SimCLR Augmentation (view1 + view2 = same strong aug)
# ============================================================
class SimCLRAugmentation:
    """SimCLR 双视图增强"""

    def __init__(self, image_size=256):
        self.transform = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.3, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, img):
        return self.transform(img), self.transform(img)


# ============================================================
# Evaluation Transform (v2: 256px)
# ============================================================
class EvalTransform:
    def __init__(self, image_size=256, is_train=False):
        if is_train:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __call__(self, img):
        return self.transform(img)
