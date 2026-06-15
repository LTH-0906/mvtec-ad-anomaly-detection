"""KNN 异常检测器: 图像级评分 + 多尺度像素级异常热力图"""

import numpy as np
import cv2
import faiss
from collections import OrderedDict

import torch
import torch.nn.functional as F


# ============================================================
# 图像级 KNN 检测器
# ============================================================
class KNNDetector:
    """基于 KNN 距离的异常检测"""

    def __init__(self, k=5):
        self.k = k
        self.index = None

    def fit(self, train_features: np.ndarray):
        """构建 Faiss 索引 (L2 normalize → cosine similarity)"""
        features = train_features.copy()
        features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
        dim = features.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(features.astype(np.float32))

    def score(self, test_features: np.ndarray) -> np.ndarray:
        """图像级异常评分: 1 - mean cosine similarity to k nearest neighbors"""
        test_norm = test_features.copy()
        test_norm = test_norm / (np.linalg.norm(test_norm, axis=1, keepdims=True) + 1e-12)
        distances, _ = self.index.search(test_norm.astype(np.float32), self.k)
        mean_sim = distances.mean(axis=1)
        return 1.0 - mean_sim


# ============================================================
# 多尺度像素级异常热力图生成器
# ============================================================
class MultiScaleAnomalyMapGenerator:
    """多尺度空间特征 KNN 异常定位

    从 ResNet-50 的 layer1/2/3 提取空间特征图, 逐像素做 KNN
    匹配得到异常热力图, 用于离群可视化和缺陷定位。
    """

    def __init__(self, encoder, device, image_size=224, k=5, pool_size=16):
        self.encoder = encoder
        self.device = device
        self.image_size = image_size
        self.k = k
        self.pool_size = pool_size
        self.features: OrderedDict = OrderedDict()
        self._handles = []
        self._register_hooks()

    # ----------------------------------------------------------
    # Hook: 捕获中间层特征图
    # ----------------------------------------------------------
    def _register_hooks(self):
        def hook_fn(name):
            def hook(module, _input, output):
                self.features[name] = output
            return hook

        for layer_name in ["layer1", "layer2", "layer3"]:
            layer = getattr(self.encoder, layer_name, None)
            if layer is not None:
                self._handles.append(
                    layer.register_forward_hook(hook_fn(layer_name))
                )

    def _remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ----------------------------------------------------------
    # 提取多尺度空间特征
    # ----------------------------------------------------------
    def _extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播并返回拼接后的多尺度空间特征图

        Returns:
            (B, 1792, pool_size, pool_size)
            1792 = layer1(256) + layer2(512) + layer3(1024)
        """
        self.features.clear()
        _ = self.encoder(x)  # 触发 hooks, 同时返回 (B, 2048) 全局特征

        # AdaptiveAvgPool 统一到相同空间尺寸
        f1 = F.adaptive_avg_pool2d(
            self.features["layer1"], (self.pool_size, self.pool_size))
        f2 = F.adaptive_avg_pool2d(
            self.features["layer2"], (self.pool_size, self.pool_size))
        f3 = F.adaptive_avg_pool2d(
            self.features["layer3"], (self.pool_size, self.pool_size))

        return torch.cat([f1, f2, f3], dim=1)  # (B, 256+512+1024, H, W)

    # ----------------------------------------------------------
    # 构建正常样本空间特征库
    # ----------------------------------------------------------
    def build_bank(self, train_loader, max_bank_size=60000):
        """遍历训练集, 收集所有空间位置的特征向量, 构建 Faiss 索引"""
        all_features = []
        self.encoder.eval()

        with torch.no_grad():
            for batch in train_loader:
                img = batch["image"].to(self.device)
                sf = self._extract_spatial_features(img)       # (B, C, H, W)
                B, C, H, W = sf.shape
                features = sf.permute(0, 2, 3, 1).reshape(-1, C)  # (B*H*W, C)
                all_features.append(features.cpu().numpy())

        bank = np.concatenate(all_features, axis=0)  # (N_total, C)

        # 随机下采样控制内存
        if len(bank) > max_bank_size:
            idx = np.random.choice(len(bank), max_bank_size, replace=False)
            bank = bank[idx]

        # L2 归一化 → 内积 = 余弦相似度
        bank = bank / (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-12)

        dim = bank.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(bank.astype(np.float32))
        print(f"  [Bank] {len(bank)} 个空间特征向量 (dim={dim})")

    # ----------------------------------------------------------
    # 图像级评分: 空间特征聚合 (batch)
    # ----------------------------------------------------------
    def predict(self, loader) -> np.ndarray:
        """用空间特征 max-pool 计算图像级异常分数

        对每张图的所有空间位置做 KNN, 取最大异常值作为图像级分数。
        这比全局 avgpool 特征对局部缺陷敏感得多。
        """
        all_scores = []
        self.encoder.eval()
        with torch.no_grad():
            for batch in loader:
                img = batch["image"].to(self.device)
                sf = self._extract_spatial_features(img)      # (B, C, H, W)
                B, C, H, W = sf.shape
                features = sf.permute(0, 2, 3, 1).reshape(-1, C)  # (B*H*W, C)
                features_np = features.cpu().numpy()
                features_np = features_np / (
                    np.linalg.norm(features_np, axis=1, keepdims=True) + 1e-12)

                distances, _ = self.index.search(
                    features_np.astype(np.float32), self.k)
                raw_scores = 1.0 - distances.mean(axis=1)     # (B*H*W,)
                raw_scores = raw_scores.reshape(B, H, W)
                img_scores = raw_scores.max(axis=(1, 2))       # (B,)
                all_scores.append(img_scores)
        return np.concatenate(all_scores)

    # ----------------------------------------------------------
    # 生成单张图像的热力图
    # ----------------------------------------------------------
    def generate(self, img_tensor: torch.Tensor,
                 original_rgb: np.ndarray):
        """对单张测试图像生成异常热力图

        Args:
            img_tensor: 预处理后的张量 (3, H, W)
            original_rgb: 原始 RGB 图像 (H_orig, W_orig, 3), 用于确定上采样尺寸

        Returns:
            (anomaly_map, image_score)
            anomaly_map: (H_orig, W_orig) float ndarray, 值域 [0, 1]
            image_score: float, 空间最大异常分数 (未归一化, 用于排序)
        """
        self.encoder.eval()
        img_batch = img_tensor.unsqueeze(0).to(self.device)  # (1, 3, H, W)

        with torch.no_grad():
            sf = self._extract_spatial_features(img_batch)   # (1, C, H, W)

        C, H, W = sf.shape[1], sf.shape[2], sf.shape[3]
        features = sf.permute(0, 2, 3, 1).reshape(-1, C)     # (H*W, C)
        features_np = features.cpu().numpy()
        features_np = features_np / (
            np.linalg.norm(features_np, axis=1, keepdims=True) + 1e-12)

        # KNN 搜索 → 异常分数 = 1 - 平均余弦相似度
        distances, _ = self.index.search(features_np.astype(np.float32), self.k)
        raw_scores = 1.0 - distances.mean(axis=1)              # (H*W,)

        # 图像级分数: max over spatial positions (归一化前)
        image_score = float(raw_scores.max())

        # 整形 → 上采样 → 高斯平滑 → 归一化
        anomaly_map = raw_scores.reshape(H, W)

        orig_h, orig_w = original_rgb.shape[:2]
        anomaly_map = cv2.resize(
            anomaly_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        anomaly_map = cv2.GaussianBlur(anomaly_map, (5, 5), 0)

        if anomaly_map.max() > anomaly_map.min():
            anomaly_map = (anomaly_map - anomaly_map.min()) / (
                anomaly_map.max() - anomaly_map.min())

        return anomaly_map, image_score
