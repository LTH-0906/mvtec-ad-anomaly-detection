"""生成所有类别的异常热力图 — MoCo v3 + SimCLR"""

import sys
sys.path.insert(0, "d:/人工智能sy/期末考核/工业视觉类")

from config import cfg
from evaluate import evaluate_spatial
from visualize import plot_heatmaps


def main():
    methods = ["moco_v3", "simclr"]

    for method in methods:
        print(f"\n{'='*60}")
        print(f"Method: {method}")
        print(f"{'='*60}")

        for cat in cfg.categories:
            print(f"\n--- {cat} ---")

            # Step 1: 评估 → 获取 scores / labels (自动提取特征)
            try:
                scores, labels, metrics = evaluate_spatial(cat, method=method)
            except Exception as e:
                print(f"  [SKIP] 评估失败: {e}")
                continue

            # Step 2: 生成热力图
            try:
                save_path = plot_heatmaps(
                    cat, scores, labels, method=method,
                    num_defect=5, num_normal=2,
                )
                print(f"  热力图已保存: {save_path}")
            except Exception as e:
                print(f"  [SKIP] 热力图生成失败: {e}")
                import traceback
                traceback.print_exc()

    print("\n完成！所有热力图已保存到:", cfg.figure_dir)


if __name__ == "__main__":
    main()
