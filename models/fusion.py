import torch
import torch.nn as nn


class AttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim * 2, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, f1, f2):
        w = torch.softmax(self.att(torch.cat([f1, f2], dim=1)), dim=1)
        fused = w[:, :1] * f1 + w[:, 1:2] * f2
        return fused, w
