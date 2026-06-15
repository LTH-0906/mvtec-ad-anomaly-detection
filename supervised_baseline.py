"""有监督 ResNet-50 分类器 Baseline"""

import numpy as np
import cv2
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from PIL import Image

from config import cfg as default_cfg
from dataset import MVTecADDataset, EvalTransform
from utils import set_seed


class SupervisedClassifier(nn.Module):
    """ResNet-50 + 分类头"""

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(
            "resnet50", pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        self.head = nn.Linear(2048, num_classes)

    def forward(self, x):
        feat = self.encoder(x)
        return self.head(feat)

    def extract_features(self, x):
        return self.encoder(x)


class SubsetDataset(Dataset):
    """从路径列表构建的数据集子集"""

    def __init__(self, paths, types, type_to_id, transform):
        self.paths = paths
        self.types = types
        self.type_to_id = type_to_id
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from utils import imread_unicode
        img = imread_unicode(self.paths[idx])
        if img is None:
            raise RuntimeError(f"Cannot read: {self.paths[idx]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        label_id = self.type_to_id[self.types[idx]]
        return img, label_id


def train_supervised(category: str, cfg=None, device=None):
    """训练有监督分类器, 返回 anomaly scores 和 ground truth labels"""
    if cfg is None:
        cfg = default_cfg
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(cfg.seed)
    checkpoint_path = cfg.sup_checkpoint(category)

    print(f"\n{'='*60}")
    print(f"[Supervised Baseline] Category: {category}")
    print(f"{'='*60}")

    # 收集数据
    dataset = MVTecADDataset(cfg.data_dir, category, mode="test", transform=None)
    all_paths = [str(p) for p in dataset.paths]
    all_types = list(dataset.defect_types)

    # 分层划分
    train_indices, val_indices = train_test_split(
        np.arange(len(all_paths)), test_size=0.3, stratify=all_types,
        random_state=cfg.seed
    )

    unique_types = sorted(set(all_types))
    type_to_id = {t: i for i, t in enumerate(unique_types)}
    num_classes = len(unique_types)
    print(f"类别数: {num_classes} | 类型: {unique_types}")
    print(f"训练样本: {len(train_indices)} | 验证样本: {len(val_indices)}")

    train_transform = EvalTransform(cfg.image_size, is_train=True)
    val_transform = EvalTransform(cfg.image_size, is_train=False)

    train_paths = [all_paths[i] for i in train_indices]
    train_types = [all_types[i] for i in train_indices]
    val_paths = [all_paths[i] for i in val_indices]
    val_types = [all_types[i] for i in val_indices]

    train_ds = SubsetDataset(train_paths, train_types, type_to_id, train_transform)
    val_ds = SubsetDataset(val_paths, val_types, type_to_id, val_transform)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True,
                              persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

    # 模型
    model = SupervisedClassifier(num_classes=num_classes, pretrained=False)
    model = model.to(device)

    # 类别权重 (inverse frequency)
    train_label_ids = [type_to_id[t] for t in train_types]
    counts = np.bincount(train_label_ids, minlength=num_classes)
    class_weights = 1.0 / (counts + 1)
    class_weights = class_weights / class_weights.sum() * num_classes
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.sup_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.sup_epochs)
    scaler = GradScaler("cuda", enabled=cfg.amp)

    best_acc = 0.0

    for epoch in range(cfg.sup_epochs):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with autocast("cuda", enabled=cfg.amp):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)
        acc = correct / total

        if acc > best_acc:
            best_acc = acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "acc": acc,
                "type_to_id": type_to_id,
                "unique_types": unique_types,
            }, checkpoint_path)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {acc:.4f}")

    print(f"Supervised training done. Best Val Acc: {best_acc:.4f}")

    # === 异常评分: 特征到 "good" 中心距离 ===
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # 训练集 good 中心
    all_train_feats, all_train_lbls = [], []
    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            feats = model.extract_features(imgs).cpu().numpy()
            all_train_feats.append(feats)
            all_train_lbls.append(labels.numpy())

    all_train_feats = np.concatenate(all_train_feats, axis=0)
    all_train_lbls = np.concatenate(all_train_lbls, axis=0)

    good_mask = all_train_lbls == type_to_id["good"]
    if good_mask.sum() > 0:
        good_center = all_train_feats[good_mask].mean(axis=0, keepdims=True)
    else:
        good_center = all_train_feats.mean(axis=0, keepdims=True)

    # 验证集评分
    all_val_feats, all_val_lbls = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            feats = model.extract_features(imgs).cpu().numpy()
            all_val_feats.append(feats)
            all_val_lbls.append(labels.numpy())

    all_val_feats = np.concatenate(all_val_feats, axis=0)
    all_val_lbls = np.concatenate(all_val_lbls, axis=0)

    good_center_norm = good_center / (np.linalg.norm(good_center, axis=1, keepdims=True) + 1e-12)
    val_norm = all_val_feats / (np.linalg.norm(all_val_feats, axis=1, keepdims=True) + 1e-12)
    anomaly_scores = 1.0 - (val_norm @ good_center_norm.T).ravel()

    gt_labels = np.array([0 if t == "good" else 1 for t in val_types])

    return anomaly_scores, gt_labels, best_acc
