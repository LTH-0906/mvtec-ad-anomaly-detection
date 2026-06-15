"""评估模块: AUC/F1/AP + MoCo v3 / SimCLR / Supervised"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score

from config import cfg


def compute_metrics(scores: np.ndarray, labels: np.ndarray):
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    thresholds = np.linspace(scores.min(), scores.max(), 200)
    best_f1, best_thresh = 0.0, 0.0
    for t in thresholds:
        preds = (scores >= t).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return {"auc": auc, "ap": ap, "best_f1": best_f1, "best_threshold": best_thresh}


def evaluate_method(category: str, method: str = "moco_v3"):
    """评估自监督方法: method in ('moco_v3', 'simclr')"""
    import torch
    from knn_detector import KNNDetector
    from dataset import MVTecADDataset, EvalTransform
    from torch.utils.data import DataLoader
    from utils import set_seed

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    print(f"\n[{method}] Evaluating: {category}")
    print(f"  Checkpoint from epoch {state.get('epoch', '?')}, loss={state.get('loss', '?'):.4f}")

    # 图像级特征提取 (avgpool → 2048)
    for mode in ["train", "test"]:
        ds = MVTecADDataset(cfg.data_dir, category, mode=mode,
                            transform=EvalTransform(cfg.image_size))
        loader = DataLoader(ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

        feats, lbls, types = [], [], []
        with torch.no_grad():
            for batch in loader:
                img = batch["image"].to(device)
                feat = encoder(img)
                feats.append(feat.cpu().numpy())
                lbls.append(batch["label"].numpy())
                types.append(batch["defect_type"])

        if mode == "train":
            np.save(cfg.feature_path(category, f"{method}_train"),
                    np.concatenate(feats, axis=0))
        else:
            np.save(cfg.feature_path(category, f"{method}_test"),
                    np.concatenate(feats, axis=0))
            np.save(cfg.label_path(category), np.concatenate(lbls, axis=0))
            np.save(cfg.type_path(category), np.concatenate(types, axis=0))

    # KNN 异常评分
    train_feat = np.load(cfg.feature_path(category, f"{method}_train"))
    test_feat = np.load(cfg.feature_path(category, f"{method}_test"))
    test_labels = np.load(cfg.label_path(category))

    detector = KNNDetector(k=cfg.k)
    detector.fit(train_feat)
    scores = detector.score(test_feat)

    metrics = compute_metrics(scores, test_labels)
    print(f"  AUC: {metrics['auc']:.4f} | AP: {metrics['ap']:.4f} | F1: {metrics['best_f1']:.4f}")

    return scores, test_labels, metrics


def evaluate_spatial(category: str, method: str = "moco_v3"):
    """空间特征聚合评估: 用多尺度空间 KNN max-pool 替代全局 avgpool

    比 evaluate_method 对局部缺陷敏感得多, 分数范围更大。
    """
    import torch
    from knn_detector import MultiScaleAnomalyMapGenerator
    from dataset import MVTecADDataset, EvalTransform
    from torch.utils.data import DataLoader
    from utils import set_seed

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    print(f"\n[{method}] Spatial Evaluation: {category}")
    print(f"  Checkpoint from epoch {state.get('epoch', '?')}, loss={state.get('loss', '?'):.4f}")

    # 训练集 DataLoader (用于构建空间特征库)
    train_ds = MVTecADDataset(cfg.data_dir, category, mode="train",
                              transform=EvalTransform(cfg.image_size))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=True)

    # 测试集 DataLoader (用于预测)
    test_ds = MVTecADDataset(cfg.data_dir, category, mode="test",
                             transform=EvalTransform(cfg.image_size))
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                             num_workers=cfg.num_workers, pin_memory=True)

    # 构建空间特征库 → 预测
    generator = MultiScaleAnomalyMapGenerator(encoder, device, cfg.image_size, cfg.k)
    generator.build_bank(train_loader)
    scores = generator.predict(test_loader)

    # 收集标签
    test_labels = np.array([test_ds.labels[i] for i in range(len(test_ds))])

    metrics = compute_metrics(scores, test_labels)
    print(f"  AUC: {metrics['auc']:.4f} | AP: {metrics['ap']:.4f} | F1: {metrics['best_f1']:.4f}")

    return scores, test_labels, metrics


def evaluate_supervised(category: str):
    """评估有监督 Baseline"""
    import torch
    from supervised_baseline import train_supervised
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores, labels, acc = train_supervised(category, cfg, device)
    metrics = compute_metrics(scores, labels)
    print(f"  AUC: {metrics['auc']:.4f} | AP: {metrics['ap']:.4f} | F1: {metrics['best_f1']:.4f}")
    return scores, labels, metrics


def generate_comparison_table(moco_results: dict, simclr_results: dict, sup_results: dict):
    """生成三方对比表: MoCo v3 vs SimCLR vs Supervised"""
    rows = []
    for cat in cfg.categories:
        m = moco_results.get(cat, {})
        s = simclr_results.get(cat, {})
        sup = sup_results.get(cat, {})

        rows.append({
            "类别": cat,
            "MoCo v3 AUC": f"{m.get('auc', 0):.4f}",
            "SimCLR AUC": f"{s.get('auc', 0):.4f}",
            "Supervised AUC": f"{sup.get('auc', 0):.4f}",
            "MoCo v3 AP": f"{m.get('ap', 0):.4f}",
            "SimCLR AP": f"{s.get('ap', 0):.4f}",
            "Supervised AP": f"{sup.get('ap', 0):.4f}",
            "MoCo v3 F1": f"{m.get('best_f1', 0):.4f}",
            "SimCLR F1": f"{s.get('best_f1', 0):.4f}",
            "Supervised F1": f"{sup.get('best_f1', 0):.4f}",
        })

    df = pd.DataFrame(rows)

    # Average row
    avg = {"类别": "平均"}
    for col in df.columns:
        if col != "类别":
            avg[col] = f"{df[col].astype(float).mean():.4f}"
    rows.append(avg)
    df = pd.DataFrame(rows)

    csv_path = cfg.result_dir / "auc_comparison_v2.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n对比表已保存: {csv_path}")
    print(df.to_string(index=False))
    return df
