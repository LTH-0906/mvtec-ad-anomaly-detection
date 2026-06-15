"""MoCo v3 自监督预训练"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from config import cfg
from dataset import MVTecADDataset, MoCoAugmentation
from moco_v3 import MoCoV3, cosine_momentum
from utils import set_seed


def train_one_category(category: str):
    """对单个类别进行 MoCo v3 自监督预训练"""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = cfg.moco_checkpoint(category)

    print(f"\n{'='*60}")
    print(f"[MoCo v3] Training: {category}")
    print(f"{'='*60}")
    print(f"Device: {device} | AMP: {cfg.amp} | Batch: {cfg.batch_size} | Epochs: {cfg.epochs}")

    # Dataset (仅 train/good)
    dataset = MVTecADDataset(cfg.data_dir, category, mode="train",
                             transform=MoCoAugmentation(cfg.image_size))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, drop_last=True,
                        pin_memory=True, persistent_workers=cfg.num_workers > 0)
    print(f"训练样本数: {len(dataset)} | Batches: {len(loader)}")

    # Model
    model = MoCoV3(proj_dim=cfg.moco_proj_dim, proj_hidden=cfg.moco_proj_hidden,
                   pred_hidden=cfg.moco_pred_hidden, temperature=cfg.moco_temperature,
                   momentum=cfg.moco_momentum_start, grad_checkpoint=False)
    model = model.to(device)
    model.train()

    # Optimizer (仅 query 侧参数)
    query_params = list(model.query_encoder.parameters()) + \
                   list(model.query_projector.parameters()) + \
                   list(model.query_predictor.parameters())
    optimizer = torch.optim.AdamW(query_params, lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scaler = GradScaler("cuda", enabled=cfg.amp)

    # LR warmup + cosine schedule
    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float("inf")
    history = []

    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs}", leave=False)
        for batch in pbar:
            x1 = batch["image"][0].to(device)
            x2 = batch["image"][1].to(device)

            optimizer.zero_grad()

            with autocast("cuda", enabled=cfg.amp):
                loss = model(x1, x2)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # EMA 更新 momentum encoder
            m = cosine_momentum(epoch, cfg.epochs, cfg.moco_momentum_start, cfg.moco_momentum_end)
            model.update_momentum(m)

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "m": f"{m:.4f}"})

        avg_loss = epoch_loss / len(loader)
        scheduler.step()
        elapsed = time.time() - t0
        history.append(avg_loss)

        print(f"  Epoch {epoch+1:3d}/{cfg.epochs} | Loss: {avg_loss:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e} | Time: {elapsed:.1f}s")

        # 保存最佳 checkopint
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }, checkpoint_path)
            print(f"  -> Best checkpoint saved (loss={avg_loss:.4f})")

    print(f"Training done. Best loss: {best_loss:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    return checkpoint_path


if __name__ == "__main__":
    import sys
    cat = sys.argv[1] if len(sys.argv) > 1 else cfg.categories[0]
    train_one_category(cat)
