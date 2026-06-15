"""全面更新: 空间特征评估 + 监督 baseline + 对比表/图"""

import sys
sys.path.insert(0, "d:/人工智能sy/期末考核/工业视觉类")

from config import cfg
from evaluate import evaluate_spatial, evaluate_supervised, compute_metrics
from visualize import plot_auc_comparison
import numpy as np


def main():
    moco_results = {}
    simclr_results = {}
    sup_results = {}

    # ================================================================
    # 1. 空间特征评估 (MoCo v3 + SimCLR)
    # ================================================================
    for method, storage in [("moco_v3", moco_results), ("simclr", simclr_results)]:
        print(f"\n{'#'*60}")
        print(f"# Spatial Scoring: {method}")
        print(f"{'#'*60}")
        for cat in cfg.categories:
            try:
                scores, labels, metrics = evaluate_spatial(cat, method=method)
                storage[cat] = metrics
                print(f"  [{cat}] AUC={metrics['auc']:.4f}  AP={metrics['ap']:.4f}  F1={metrics['best_f1']:.4f}")
            except Exception as e:
                print(f"  [{cat}] FAILED: {e}")
                storage[cat] = {"auc": 0, "ap": 0, "best_f1": 0}

    # ================================================================
    # 2. 监督 baseline
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"# Supervised Baseline")
    print(f"{'#'*60}")
    for cat in cfg.categories:
        try:
            scores, labels, metrics = evaluate_supervised(cat)
            sup_results[cat] = metrics
            print(f"  [{cat}] AUC={metrics['auc']:.4f}  AP={metrics['ap']:.4f}  F1={metrics['best_f1']:.4f}")
        except Exception as e:
            print(f"  [{cat}] FAILED: {e}")
            import traceback
            traceback.print_exc()
            sup_results[cat] = {"auc": 0, "ap": 0, "best_f1": 0}

    # ================================================================
    # 3. 生成对比表 (CSV)
    # ================================================================
    print(f"\n{'='*60}")
    print("生成对比表...")

    import pandas as pd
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
    avg = {"类别": "平均"}
    for col in df.columns:
        if col != "类别":
            avg[col] = f"{df[col].astype(float).mean():.4f}"
    df = pd.concat([df, pd.DataFrame([avg])], ignore_index=True)

    csv_path = cfg.result_dir / "auc_comparison_v2.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"对比表已保存: {csv_path}")
    print(df.to_string(index=False))

    # ================================================================
    # 4. 生成对比图 (PNG)
    # ================================================================
    print(f"\n生成对比图...")
    chart_path = plot_auc_comparison(moco_results, simclr_results, sup_results)
    print(f"对比图已保存: {chart_path}")

    print(f"\n{'='*60}")
    print("全部更新完成!")
    print(f"输出目录: {cfg.figure_dir}")
    print(f"结果目录: {cfg.result_dir}")


if __name__ == "__main__":
    main()
