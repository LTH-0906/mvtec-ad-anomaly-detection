"""可视化模块 v2: t-SNE + heatmaps + AUC chart + PRO curves"""

import random
import numpy as np
import cv2
import torch
from pathlib import Path
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from config import cfg
from utils import set_seed, imread_unicode


# ============================================================
# t-SNE
# ============================================================
def plot_tsne(category: str, method: str = "moco_v3"):
    set_seed(cfg.seed)
    train_feat = np.load(cfg.feature_path(category, f"{method}_train"))
    test_feat = np.load(cfg.feature_path(category, f"{method}_test"))
    test_labels = np.load(cfg.label_path(category))

    max_samples = 500
    n_train = min(len(train_feat), max_samples // 2)
    n_test = min(len(test_feat), max_samples // 2)
    train_idx = np.random.choice(len(train_feat), n_train, replace=False)
    test_idx = np.random.choice(len(test_feat), n_test, replace=False)

    all_feat = np.concatenate([train_feat[train_idx], test_feat[test_idx]], axis=0)

    print(f"[t-SNE] {category}({method}): {all_feat.shape[0]} samples...")
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=cfg.seed)
    embedded = tsne.fit_transform(all_feat)

    train_emb = embedded[:n_train]
    test_emb = embedded[n_train:]
    test_lbl = test_labels[test_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(train_emb[:, 0], train_emb[:, 1], c="#4C72B0", s=15, alpha=0.6,
               label="Train (Normal)")
    ax.scatter(test_emb[test_lbl == 0, 0], test_emb[test_lbl == 0, 1],
               c="#55A868", s=25, alpha=0.8, edgecolors="black", linewidths=0.5,
               label="Test (Normal)")
    ax.scatter(test_emb[test_lbl == 1, 0], test_emb[test_lbl == 1, 1],
               c="#C44E52", s=40, alpha=0.8, edgecolors="black", linewidths=0.8,
               marker="^", label="Test (Defect)")
    ax.set_title(f"t-SNE Feature Space — {category} ({method})", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")

    save_path = cfg.figure_dir / f"{category}_{method}_tsne.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ============================================================
# 异常热力图
# ============================================================
def plot_heatmaps(category: str, scores: np.ndarray, labels: np.ndarray,
                  method: str = "moco_v3", num_defect=5, num_normal=2):
    from knn_detector import MultiScaleAnomalyMapGenerator
    from torch.utils.data import DataLoader
    from dataset import MVTecADDataset, EvalTransform

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load encoder
    if method == "moco_v3":
        from moco_v3 import MoCoV3
        ckpt_path = cfg.moco_checkpoint(category)
        model = MoCoV3(proj_dim=cfg.moco_proj_dim, proj_hidden=cfg.moco_proj_hidden,
                       pred_hidden=cfg.moco_pred_hidden, temperature=cfg.moco_temperature,
                       momentum=cfg.moco_momentum_start, grad_checkpoint=False)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        encoder = model.query_encoder
    else:
        from simclr import SimCLR
        ckpt_path = cfg.simclr_checkpoint(category)
        model = SimCLR(proj_dim=cfg.simclr_proj_dim, proj_hidden=cfg.simclr_proj_hidden,
                       temperature=cfg.simclr_temperature)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        encoder = model.encoder

    encoder = encoder.to(device)
    encoder.eval()

    # Build spatial bank
    train_ds = MVTecADDataset(cfg.data_dir, category, mode="train",
                              transform=EvalTransform(cfg.image_size))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=True)

    generator = MultiScaleAnomalyMapGenerator(encoder, device, cfg.image_size, cfg.k)
    generator.build_bank(train_loader)

    test_ds = MVTecADDataset(cfg.data_dir, category, mode="test", transform=None)
    defect_idx = [i for i, l in enumerate(labels) if l == 1]
    normal_idx = [i for i, l in enumerate(labels) if l == 0]
    selected = (random.sample(defect_idx, min(num_defect, len(defect_idx))) +
                random.sample(normal_idx, min(num_normal, len(normal_idx))))

    eval_tf = EvalTransform(cfg.image_size)

    n_cols = 3
    n_rows = len(selected)
    fig = plt.figure(figsize=(12, 3.5 * n_rows))

    for row_idx, sample_idx in enumerate(selected):
        img_path = test_ds.paths[sample_idx]
        original = imread_unicode(str(img_path))
        if original is None:
            continue
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        img_pil = Image.fromarray(original_rgb)
        img_tensor = eval_tf(img_pil)
        heatmap, spatial_score = generator.generate(img_tensor, original_rgb)

        heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(original_rgb, 0.5, heatmap_colored, 0.5, 0)

        defect_type = test_ds.defect_types[sample_idx]
        gt_path = cfg.data_dir / category / "ground_truth" / defect_type / (Path(img_path).stem + "_mask.png")
        gt_mask = None
        if gt_path.exists():
            gt_mask = imread_unicode(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if gt_mask is not None and gt_mask.max() > 0:
                gt_mask = (gt_mask > 128).astype(np.uint8) * 255

        score_val = spatial_score  # 空间最大异常分数 (来自多尺度 KNN)

        ax0 = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + 1)
        ax0.imshow(original_rgb)
        ax0.set_xticks([]); ax0.set_yticks([])
        if row_idx == 0: ax0.set_title("Original", fontsize=11, fontweight="bold")
        ax0.set_ylabel(f"{defect_type}\nScore:{score_val:.3f}", fontsize=8)

        ax1 = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + 2)
        ax1.imshow(overlay)
        ax1.set_xticks([]); ax1.set_yticks([])
        if row_idx == 0: ax1.set_title("Anomaly Heatmap", fontsize=11, fontweight="bold")

        ax2 = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + 3)
        if gt_mask is not None:
            ax2.imshow(gt_mask, cmap="gray")
        else:
            ax2.text(0.5, 0.5, "No GT", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_xticks([]); ax2.set_yticks([])
        if row_idx == 0: ax2.set_title("Ground Truth", fontsize=11, fontweight="bold")

    save_path = cfg.figure_dir / f"{category}_{method}_heatmaps.png"
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ============================================================
# AUC 三项对比
# ============================================================
def plot_auc_comparison(moco_results: dict, simclr_results: dict, sup_results: dict):
    categories = list(cfg.categories)
    moco_aucs = [moco_results.get(c, {}).get("auc", 0) for c in categories]
    simclr_aucs = [simclr_results.get(c, {}).get("auc", 0) for c in categories]
    sup_aucs = [sup_results.get(c, {}).get("auc", 0) for c in categories]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 7))
    b1 = ax.bar(x - width, moco_aucs, width, label="MoCo v3", color="#4C72B0", edgecolor="white")
    b2 = ax.bar(x, simclr_aucs, width, label="SimCLR", color="#DD8452", edgecolor="white")
    b3 = ax.bar(x + width, sup_aucs, width, label="Supervised", color="#C44E52", edgecolor="white")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
                    ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel("Image-level AUC-ROC", fontsize=12)
    ax.set_title("Anomaly Detection: MoCo v3 vs SimCLR vs Supervised", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.2)
    ax.grid(axis="y", alpha=0.3)

    save_path = cfg.figure_dir / "auc_comparison_v2.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


