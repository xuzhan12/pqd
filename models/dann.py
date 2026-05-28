import torch
import torch.nn as nn
from models.grl import grl


class DANNBranch(nn.Module):
    def __init__(self, in_len=1280, feat_dim=128, n_classes=27, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fe = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feat_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cls = nn.Linear(feat_dim, n_classes)
        self.dom = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x, lambd=1.0):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        z = self.conv(x)
        f = self.fe(z)
        y = self.cls(f)
        d = self.dom(grl(f, lambd))
        return f, y, d
