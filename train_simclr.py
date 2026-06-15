"""SimCLR 训练循环"""

import math
import time

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from config import cfg
from dataset import MVTecADDataset, SimCLRAugmentation
from simclr import SimCLR
from utils import set_seed


def train_simclr(category: str):
    """对单个类别进行 SimCLR 自监督预训练"""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = cfg.simclr_checkpoint(category)

    print(f"\n{'='*60}")
    print(f"[SimCLR] Training: {category}")
    print(f"{'='*60}")
    print(f"Device: {device} | Batch: {cfg.batch_size} | Epochs: {cfg.epochs} | Size: {cfg.image_size}")

    ds = MVTecADDataset(cfg.data_dir, category, mode="train",
                        transform=SimCLRAugmentation(cfg.image_size))
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, drop_last=True,
                        pin_memory=True, persistent_workers=cfg.num_workers > 0)
    print(f"Train samples: {len(ds)} | Batches: {len(loader)}")

    model = SimCLR(proj_dim=cfg.simclr_proj_dim, proj_hidden=cfg.simclr_proj_hidden,
                   temperature=cfg.simclr_temperature).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = GradScaler("cuda", enabled=cfg.amp)

    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_loss = float("inf")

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

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(loader)
        scheduler.step()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{cfg.epochs} | Loss: {avg_loss:.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e} | Time: {time.time()-t0:.1f}s")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "loss": avg_loss,
            }, checkpoint_path)

    print(f"SimCLR done. Best loss: {best_loss:.4f}")
    return checkpoint_path


if __name__ == "__main__":
    import sys
    cat = sys.argv[1] if len(sys.argv) > 1 else cfg.categories[0]
    train_simclr(cat)
