"""Frequency-specific 1-D RepVGG blocks with exact evaluation-time fusion."""
import torch
from torch import nn
from torch.nn import functional as F


class DifferenceBranch(nn.Module):
    """Learned channel mixing of x[t] - x[t-1], with zero left boundary."""
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.mix = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.stride = stride

    def forward(self, x):
        difference = x - F.pad(x, (1, 0))[..., :-1]
        return self.bn(self.mix(difference)[..., ::self.stride])


class RepVGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, band, stride=1, deploy=False):
        super().__init__()
        if band not in ('high', 'low'):
            raise ValueError('band must be high or low')
        self.kernel_size = 3 if band == 'high' else 15
        self.in_channels, self.out_channels = in_channels, out_channels
        self.stride = stride
        self.relu = nn.ReLU(inplace=True)
        if deploy:
            self.reparam = nn.Conv1d(in_channels, out_channels, self.kernel_size,
                                     stride, self.kernel_size // 2, bias=True)
        else:
            specs = [(3, 1), (1, 1)] if band == 'high' else [(15, 1), (3, 2), (5, 3), (1, 1)]
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(in_channels, out_channels, k, stride,
                                         d * (k // 2), dilation=d, bias=False),
                              nn.BatchNorm1d(out_channels)) for k, d in specs])
            self.identity = nn.BatchNorm1d(in_channels) if in_channels == out_channels and stride == 1 else None
            self.diff = DifferenceBranch(in_channels, out_channels, stride) if band == 'high' else None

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
        return kernel * scale[:, None, None], bn.bias - bn.running_mean * scale

    def get_equivalent_kernel_bias(self):
        if hasattr(self, 'reparam'):
            return self.reparam.weight, self.reparam.bias
        ref = self.branches[0][0].weight
        kernel = ref.new_zeros(self.out_channels, self.in_channels, self.kernel_size)
        bias = ref.new_zeros(self.out_channels)
        center = self.kernel_size // 2
        for conv, bn in self.branches:
            dense = torch.zeros_like(kernel)
            k, d = conv.kernel_size[0], conv.dilation[0]
            start = center - d * (k // 2)
            dense[..., start:start + d * (k - 1) + 1:d] = conv.weight
            w, b = self._fold_bn(dense, bn)
            kernel, bias = kernel + w, bias + b
        if self.identity is not None:
            identity = torch.zeros_like(kernel)
            idx = torch.arange(self.in_channels, device=kernel.device)
            identity[idx, idx, center] = 1
            w, b = self._fold_bn(identity, self.identity)
            kernel, bias = kernel + w, bias + b
        if self.diff is not None:
            difference = torch.zeros_like(kernel)
            difference[..., center-1:center] = -self.diff.mix.weight
            difference[..., center:center+1] = self.diff.mix.weight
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
        self.reparam = nn.Conv1d(self.in_channels, self.out_channels, self.kernel_size,
                                self.stride, self.kernel_size // 2, bias=True).to(kernel)
        self.reparam.weight.copy_(kernel)
        self.reparam.bias.copy_(bias)
        del self.branches, self.identity, self.diff
        return self


class HFRepVGGBlock(RepVGGBlock):
    def __init__(self, in_channels, out_channels, stride=1, deploy=False):
        super().__init__(in_channels, out_channels, 'high', stride, deploy)


class LFRepVGGBlock(RepVGGBlock):
    def __init__(self, in_channels, out_channels, stride=1, deploy=False):
        super().__init__(in_channels, out_channels, 'low', stride, deploy)
