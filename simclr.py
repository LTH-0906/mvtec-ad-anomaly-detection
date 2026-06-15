"""SimCLR: Simple Framework for Contrastive Learning"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class Projector(nn.Module):
    """2层 MLP: 2048 → 512 → 128"""

    def __init__(self, in_dim=2048, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SimCLR(nn.Module):
    """
    SimCLR: Encoder + Projector + NT-Xent Loss
    - 无动量编码器
    - 无 predictor
    - 纯对比学习框架
    """

    def __init__(self, proj_dim=128, proj_hidden=512, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        self.encoder = timm.create_model(
            "resnet50", pretrained=False, num_classes=0, global_pool="avg"
        )
        self.projector = Projector(2048, proj_hidden, proj_dim)

    def forward_encoder(self, x):
        return self.encoder(x)

    def _encode(self, x1, x2):
        h1 = self.encoder(x1)
        h2 = self.encoder(x2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        return z1, z2

    def forward(self, x1, x2):
        """NT-Xent loss"""
        z1, z2 = self._encode(x1, x2)
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        batch_size = z1.size(0)
        z = torch.cat([z1, z2], dim=0)  # (2B, D)

        # Similarity matrix
        sim = (z @ z.T) / self.temperature  # (2B, 2B)

        # Mask out self-similarity
        self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(self_mask, float("-inf"))

        # Positive pairs: (i, i+B) and (i+B, i)
        pos1 = torch.cat([torch.arange(batch_size) + batch_size, torch.arange(batch_size)])
        pos2 = torch.cat([torch.arange(batch_size), torch.arange(batch_size) + batch_size])

        labels = pos1.to(z.device)

        loss = F.cross_entropy(sim, labels)
        return loss
