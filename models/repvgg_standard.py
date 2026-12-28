"""Standard RepVGG (Ding et al., CVPR 2021) transplanted to 1-D waveforms.

The layout is the official RepVGG-A0: a stride-2 stem, then four stages with
(2, 4, 14, 1) blocks of width (48, 96, 192, 1280), global average pooling and
a linear classifier.  Every training-time block sums a 3-tap conv+BN, a 1-tap
conv+BN and, when the shape allows, an identity+BN branch; at deployment the
three collapse into a single 3-tap convolution.
"""
import torch
from torch import nn

A0_BLOCKS = (2, 4, 14, 1)
A0_WIDTHS = (48, 96, 192, 1280)


class StandardRepVGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, deploy=False):
        super().__init__()
        self.in_channels, self.out_channels, self.stride = in_channels, out_channels, stride
        self.relu = nn.ReLU(inplace=True)
        if deploy:
            self.reparam = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=True)
        else:
            self.dense = nn.Sequential(nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False),
                                       nn.BatchNorm1d(out_channels))
            self.pointwise = nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                                           nn.BatchNorm1d(out_channels))
            self.identity = nn.BatchNorm1d(in_channels) if in_channels == out_channels and stride == 1 else None

    def forward(self, x):
        if hasattr(self, 'reparam'):
            return self.relu(self.reparam(x))
        y = self.dense(x) + self.pointwise(x)
        if self.identity is not None:
            y = y + self.identity(x)
        return self.relu(y)

    @staticmethod
    def _fold_bn(kernel, bn):
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return kernel * scale[:, None, None], bn.bias - bn.running_mean * scale

    def get_equivalent_kernel_bias(self):
        if hasattr(self, 'reparam'):
            return self.reparam.weight, self.reparam.bias
        kernel, bias = self._fold_bn(self.dense[0].weight, self.dense[1])
        kernel, bias = kernel.clone(), bias.clone()
        pointwise = torch.zeros_like(kernel)
        pointwise[..., 1:2] = self.pointwise[0].weight
        w, b = self._fold_bn(pointwise, self.pointwise[1])
        kernel, bias = kernel + w, bias + b
        if self.identity is not None:
            center = torch.zeros_like(kernel)
            idx = torch.arange(self.in_channels, device=kernel.device)
            center[idx, idx, 1] = 1
            w, b = self._fold_bn(center, self.identity)
            kernel, bias = kernel + w, bias + b
        return kernel, bias

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.training:
            raise RuntimeError('Call eval() before fusing BatchNorm running statistics')
        if hasattr(self, 'reparam'):
            return self
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam = nn.Conv1d(self.in_channels, self.out_channels, 3, self.stride, 1, bias=True).to(kernel)
        self.reparam.weight.copy_(kernel)
        self.reparam.bias.copy_(bias)
        del self.dense, self.pointwise, self.identity
        return self


class StandardRepVGG1D(nn.Module):
    """Plain VGG-style 1-D network: stem, four stages, global average pooling, linear."""

    def __init__(self, n_classes, blocks=A0_BLOCKS, widths=A0_WIDTHS, deploy=False):
        super().__init__()
        if len(blocks) != len(widths):
            raise ValueError('blocks and widths must have one entry per stage')
        layers = [StandardRepVGGBlock(1, widths[0], 2, deploy)]
        in_channels = widths[0]
        for width, count in zip(widths, blocks):
            for block in range(count):
                layers.append(StandardRepVGGBlock(in_channels, width, 2 if block == 0 else 1, deploy))
                in_channels = width
        self.stages = nn.Sequential(*layers)
        self.head = nn.Linear(widths[-1], n_classes)

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError('Expected [batch, time] or [batch, 1, time]')
        return self.head(self.stages(x).mean(-1))

    def switch_to_deploy(self):
        if self.training:
            raise RuntimeError('Call eval() before deployment conversion')
        for module in list(self.modules()):
            if isinstance(module, StandardRepVGGBlock):
                module.switch_to_deploy()
        return self
