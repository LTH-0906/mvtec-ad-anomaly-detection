# 工业视觉异常检测 — 基于自监督学习的 MVTec AD 异常检测

> 课程期末项目 | 工业视觉异常检测 EI 范式

## 📖 项目简介

本项目在 **MVTec AD** 工业异常检测数据集上，对比了三种异常检测范式：

| 方法 | 类型 | 核心思想 |
|------|------|---------|
| **MoCo v3** | 自监督 | 动量对比学习 + 非对称预测器 |
| **SimCLR** | 自监督 | 纯对比学习 + NT-Xent 损失 |
| **Supervised** | 有监督 | ResNet-50 分类器 + 特征距离评分 |

使用 **KNN 距离** 作为异常评分机制，并实现了**多尺度空间特征聚合**来生成像素级异常热力图，实现缺陷定位。

## 🏗️ 方法架构

```
输入图像 → ResNet-50 特征提取 → KNN 余弦距离 → 异常分数
                ↓
     多尺度空间特征 (layer1/2/3)
                ↓
         Faiss 空间特征库匹配
                ↓
           像素级热力图
```

- **骨干网络**：ResNet-50（不使用预训练权重）
- **自监督预训练**：仅使用正常样本（train/good），300 epochs
- **异常检测**：测试样本与正常特征库的 KNN 余弦距离
- **空间定位**：提取 layer1/2/3 特征图（1792 维），逐像素 KNN 匹配生成热力图

## 📊 数据集

**MVTec AD** — 工业异常检测标准数据集，包含 15 个类别的纹理和物体。

本项目选取 6 个代表性类别：

| 类别 | 类型 | 训练(正常) | 测试(正常) | 测试(异常) | 缺陷类型数 |
|------|------|:--------:|:--------:|:--------:|:--------:|
| bottle | 物体 | 209 | 20 | 63 | 3 |
| cable | 物体 | 224 | 58 | 92 | 8 |
| metal_nut | 物体 | 220 | 22 | 93 | 4 |
| capsule | 物体 | 219 | 23 | 86 | 5 |
| tile | 纹理 | 230 | 33 | 84 | 5 |
| hazelnut | 物体 | 391 | 40 | 70 | 3 |

## 📁 项目结构

```
工业视觉类/
├── config.py                 # 集中配置（路径、超参数、类别）
├── dataset.py                # MVTec AD 数据集加载 + 数据增强
├── moco_v3.py                # MoCo v3 模型定义
├── simclr.py                 # SimCLR 模型定义
├── train_moco.py             # MoCo v3 训练脚本
├── train_simclr.py           # SimCLR 训练脚本
├── supervised_baseline.py     # 有监督 Baseline（ResNet-50）
├── knn_detector.py           # KNN 异常检测器 + 多尺度热力图生成
├── evaluate.py               # 评估模块（AUC / AP / F1）
├── visualize.py              # 可视化（t-SNE / 热力图 / AUC 对比图）
├── run_heatmaps.py           # 批量生成异常热力图
├── update_all.py             # 全流程：评估 + 对比表 + 对比图
├── utils.py                  # 工具函数（随机种子、中文路径读取）
├── output/
│   ├── checkpoints/          # 模型权重（不上传 GitHub）
│   ├── features/             # 提取的特征向量 (.npy)
│   ├── figures/              # 可视化结果 (t-SNE / 热力图 / AUC 图)
│   └── results/              # 评估结果 (CSV 对比表)
└── 文档/                     # 课程论文、技术报告、图表等
```

## 🚀 快速开始

### 环境要求

- Python ≥ 3.8
- PyTorch ≥ 2.0
- CUDA（推荐，CPU 也可运行）

### 安装依赖

```bash
pip install torch torchvision timm faiss-cpu scikit-learn matplotlib pandas opencv-python pillow tqdm
```

### 训练

```bash
# MoCo v3 自监督预训练（指定类别）
python train_moco.py bottle

# SimCLR 自监督预训练
python train_simclr.py bottle

# 全部类别批量训练可在脚本中循环
```

### 评估

```bash
# 完整评估（空间特征 + 监督 Baseline + 对比表/图）
python update_all.py

# 单独评估某个方法
python -c "from evaluate import evaluate_spatial; evaluate_spatial('bottle', 'moco_v3')"

# 生成异常热力图
python run_heatmaps.py
```

## 📈 实验结果

### 图像级 AUC-ROC 对比

| 类别 | MoCo v3 | SimCLR | Supervised |
|------|:------:|:------:|:----------:|
| bottle | 0.8175 | — | 0.9825 |
| cable | 0.6222 | — | 0.7752 |
| metal_nut | 0.6168 | — | 0.9235 |
| capsule | 0.6438 | — | 0.7706 |
| tile | 0.5956 | — | 0.9615 |
| hazelnut | 0.7066 | — | 1.0000 |
| **平均** | **0.6671** | — | **0.9022** |

> 完整结果见 `output/results/auc_comparison_v2.csv`

### 可视化

- **t-SNE 特征分布**：`output/figures/*_tsne.png`
- **异常热力图**：`output/figures/*_heatmaps.png`
- **AUC 对比柱状图**：`output/figures/auc_comparison_v2.png`

## 🔑 关键技术点

1. **动量编码器**（MoCo v3）：通过 EMA 更新 momentum encoder，保持特征一致性
2. **多尺度空间特征**：融合 ResNet-50 layer1/2/3（256+512+1024=1792 维），保留空间信息
3. **Faiss 加速检索**：使用 Facebook Faiss 库高效计算大规模 KNN 余弦相似度
4. **工业适配增强**：GaussianBlur + Solarize + 适度的 ColorJitter，避免破坏工业缺陷特征

## 📝 相关文档

- [期末作业：工业视觉异常检测系统开发](./期末作业：工业视觉异常检测系统开发.docx)
- [工业视觉异常检测 EI 范式课程论文](./工业视觉异常检测EI范式课程论文.docx)
- [技术方案报告](./技术方案报告.docx)
- [MVTec AD 数据集分析报告](./MVTec_AD_数据集分析报告.docx)

## 📄 License

本项目仅用于学术课程目的。
