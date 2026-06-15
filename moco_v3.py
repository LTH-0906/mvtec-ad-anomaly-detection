"""MoCo v3 模型: Query/Momentum Encoder + Projector + Predictor + InfoNCE Loss"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ============================================================
# Projector: 3层 MLP (2048 → 4096 → 4096 → 256)
# ============================================================
class Projector(nn.Module):
    def __init__(self, in_dim=2048, hidden_dim=4096, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Predictor: 2层 MLP (256 → 4096 → 256)
# ============================================================
class Predictor(nn.Module):
    def __init__(self, in_dim=256, hidden_dim=4096, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# MoCo v3 主模型
# ============================================================
class MoCoV3(nn.Module):
    """
    MoCo v3: Momentum Contrast v3
    - query encoder (f_q): ResNet-50, 有梯度
    - momentum encoder (f_k): ResNet-50, EMA 更新, 无梯度
    - projector g (共享结构, 不共享权重): 2048 → 4096 → 4096 → 256
    - predictor h (仅 query 侧): 256 → 4096 → 256
    - 对称 InfoNCE loss
    """

    def __init__(self, proj_dim=256, proj_hidden=4096, pred_hidden=4096,
                 temperature=0.2, momentum=0.996, grad_checkpoint=True):
        super().__init__()
        self.temperature = temperature
        self.momentum = momentum
        self.grad_checkpoint = grad_checkpoint

        # Query encoder
        self.query_encoder = timm.create_model("resnet50", pretrained=False,
                                               num_classes=0, global_pool="avg")
        self.query_projector = Projector(2048, proj_hidden, proj_dim)
        self.query_predictor = Predictor(proj_dim, pred_hidden, proj_dim)

        # Momentum encoder (copy of query encoder, no grad)
        self.momentum_encoder = copy.deepcopy(self.query_encoder)
        self.momentum_projector = copy.deepcopy(self.query_projector)
        self._freeze_momentum()

        if grad_checkpoint:
            self._enable_grad_checkpoint()

    def _freeze_momentum(self):
        for p in self.momentum_encoder.parameters():
            p.requires_grad = False
        for p in self.momentum_projector.parameters():
            p.requires_grad = False

    def _enable_grad_checkpoint(self):
        """对 ResNet layer4 的每个 bottleneck block 启用 gradient checkpointing"""
        import warnings
        warnings.warn("gradient checkpointing 已禁用 (可能造成递归问题), 使用较小 batch size 代替")
        pass  # 禁用: 6GB VRAM 下 batch=32 无需 checkpoint

    @torch.no_grad()
    def update_momentum(self, m):
        """EMA 更新 momentum encoder/projector"""
        for q_param, k_param in zip(self.query_encoder.parameters(),
                                     self.momentum_encoder.parameters()):
            k_param.data = m * k_param.data + (1.0 - m) * q_param.data
        for q_param, k_param in zip(self.query_projector.parameters(),
                                     self.momentum_projector.parameters()):
            k_param.data = m * k_param.data + (1.0 - m) * q_param.data

    def forward_query_encoder(self, x):
        """仅 query encoder 前向 (用于特征提取)"""
        return self.query_encoder(x)

    def _encode(self, x1, x2):
        """返回 query 和 key 特征"""
        # Query: f_q → g_q → h_q
        q1 = self.query_encoder(x1)
        q1 = self.query_projector(q1)
        q1 = self.query_predictor(q1)

        q2 = self.query_encoder(x2)
        q2 = self.query_projector(q2)
        q2 = self.query_predictor(q2)

        # Key: f_k → g_k (stop-grad)
        with torch.no_grad():
            k1 = self.momentum_encoder(x1)
            k1 = self.momentum_projector(k1)
            k2 = self.momentum_encoder(x2)
            k2 = self.momentum_projector(k2)

        return q1, q2, k1, k2

    def forward(self, x1, x2):
        """计算对称 InfoNCE loss"""
        q1, q2, k1, k2 = self._encode(x1, x2)

        loss = self._info_nce(q1, k2) + self._info_nce(q2, k1)
        return loss * 0.5

    def _info_nce(self, q, k):
        """InfoNCE loss: -log(exp(q·k+/τ) / Σ exp(q·k_i/τ))"""
        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)
        logits = (q @ k.T) / self.temperature
        labels = torch.arange(q.size(0), device=q.device)
        return F.cross_entropy(logits, labels)


# ============================================================
# 动量 schedule 工具函数
# ============================================================
def cosine_momentum(epoch, total_epochs, m_start=0.996, m_end=1.0):
    """动量余弦退火: m_start → m_end"""
    return m_end - (m_end - m_start) * (math.cos(math.pi * epoch / total_epochs) + 1) / 2
