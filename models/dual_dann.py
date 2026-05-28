import torch.nn as nn
from models.dann import DANNBranch
from models.fusion import AttentionFusion


class DualBranchDANN(nn.Module):
    def __init__(self, in_dim=16, feat_dim=128, n_classes=27, dropout=0.2):
        super().__init__()
        self.low = DANNBranch(in_dim, feat_dim, n_classes, dropout=dropout)
        self.high = DANNBranch(in_dim, feat_dim, n_classes, dropout=dropout)
        self.fusion = AttentionFusion(feat_dim)
        self.final_cls = nn.Linear(feat_dim, n_classes)

    def forward(self, x_low, x_high, lambd=1.0):
        f_l, y_l, d_l = self.low(x_low, lambd)
        f_h, y_h, d_h = self.high(x_high, lambd)
        f, w = self.fusion(f_l, f_h)
        y = self.final_cls(f)
        return {"logits": y, "low_logits": y_l, "high_logits": y_h, "dom_low": d_l, "dom_high": d_h, "att": w, "fused": f}
