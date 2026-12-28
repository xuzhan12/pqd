"""Two-dimensional HF/LF RepVGG blocks for time-frequency inputs.

The same branch recipes as models/repvgg.py, with a 3-tap kernel across
frequency so weights are shared along that axis, and the same exact
evaluation-time fusion into one convolution.
"""
import torch
from torch import nn
from torch.nn import functional as F

SPECS = {
    'high': [((3, 3), (1, 1)), ((1, 1), (1, 1))],
    'low': [((3, 15), (1, 1)), ((3, 3), (1, 2)), ((3, 5), (1, 3)), ((1, 1), (1, 1))],
}


class DifferenceBranch2D(nn.Module):
    """Learned channel mixing of the backward difference along time, zero left boundary."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.mix = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.stride = stride

    def forward(self, x):
        difference = x - F.pad(x, (1, 0))[..., :, :-1]
        return self.bn(self.mix(difference)[..., ::self.stride[0], ::self.stride[1]])


class RepVGGBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, band, stride=1, deploy=False):
        super().__init__()
        if band not in SPECS:
            raise ValueError('band must be high or low')
        self.kernel_size = (3, 3) if band == 'high' else (3, 15)
        self.in_channels, self.out_channels = in_channels, out_channels
        self.stride = (1, stride) if isinstance(stride, int) else tuple(stride)
        self.relu = nn.ReLU(inplace=True)
        if deploy:
            self.reparam = nn.Conv2d(in_channels, out_channels, self.kernel_size, self.stride,
                                     tuple(k // 2 for k in self.kernel_size), bias=True)
        else:
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv2d(in_channels, out_channels, k, self.stride,
                                         tuple(d * (s // 2) for d, s in zip(d, k)), dilation=d, bias=False),
                              nn.BatchNorm2d(out_channels)) for k, d in SPECS[band]])
            self.identity = (nn.BatchNorm2d(in_channels)
                             if in_channels == out_channels and self.stride == (1, 1) else None)
            self.diff = DifferenceBranch2D(in_channels, out_channels, self.stride) if band == 'high' else None

    def forward(self, x):
        if hasattr(self, 'reparam'):
            return self.relu(self.reparam(x))
        y = sum(branch(x) for branch in self.branches)
        if self.identity is not None:
            y = y + self.identity(x)
        if self.diff is not None:
            y = y + self.diff(x)
        return self.relu(y)

    @staticmethod
    def _fold_bn(kernel, bn):
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return kernel * scale[:, None, None, None], bn.bias - bn.running_mean * scale

    def get_equivalent_kernel_bias(self):
        if hasattr(self, 'reparam'):
            return self.reparam.weight, self.reparam.bias
        ref = self.branches[0][0].weight
        kernel = ref.new_zeros(self.out_channels, self.in_channels, *self.kernel_size)
        bias = ref.new_zeros(self.out_channels)
        center = tuple(k // 2 for k in self.kernel_size)
        for conv, bn in self.branches:
            dense = torch.zeros_like(kernel)
            k, d = conv.kernel_size, conv.dilation
            start = tuple(c - dd * (kk // 2) for c, dd, kk in zip(center, d, k))
            # Slices (not indices) keep a 1-tap kernel's singleton dimension.
            dense[..., slice(start[0], start[0] + d[0] * (k[0] - 1) + 1, d[0]),
                  slice(start[1], start[1] + d[1] * (k[1] - 1) + 1, d[1])] = conv.weight
            w, b = self._fold_bn(dense, bn)
            kernel, bias = kernel + w, bias + b
        if self.identity is not None:
            identity = torch.zeros_like(kernel)
            idx = torch.arange(self.in_channels, device=kernel.device)
            identity[idx, idx, center[0], center[1]] = 1
            w, b = self._fold_bn(identity, self.identity)
            kernel, bias = kernel + w, bias + b
        if self.diff is not None:
            difference = torch.zeros_like(kernel)
            difference[..., center[0], slice(center[1] - 1, center[1])] = -self.diff.mix.weight[..., 0]
            difference[..., center[0], slice(center[1], center[1] + 1)] = self.diff.mix.weight[..., 0]
            w, b = self._fold_bn(difference, self.diff.bn)
            kernel, bias = kernel + w, bias + b
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.training:
            raise RuntimeError('Call eval() before fusing BatchNorm running statistics')
        if hasattr(self, 'reparam'):
            return self
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride,
                                 tuple(k // 2 for k in self.kernel_size), bias=True).to(kernel)
        self.reparam.weight.copy_(kernel)
        self.reparam.bias.copy_(bias)
        del self.branches, self.identity, self.diff
        return self
