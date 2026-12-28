import contextlib

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from models.repvgg import RepVGGBlock, HFRepVGGBlock, LFRepVGGBlock
from models.repvgg2d import RepVGGBlock2D
from models.fusion import AttentionFusion


@contextlib.contextmanager
def frozen_running_stats(module):
    """Keep BatchNorm from updating its running statistics a second time during recomputation."""
    norms = [m for m in module.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [norm.momentum for norm in norms]
    for norm in norms:
        norm.momentum = 0.0
    try:
        yield
    finally:
        for norm, momentum in zip(norms, momenta):
            norm.momentum = momentum


class SpectralStem(nn.Module):
    """3x3 convolutions over (frequency, time), shared by every frequency row.

    A 1-D branch gives every row its own weights, so a spectral-peak detector
    has to be re-learned for each row from the few samples where that row
    carries a tone.  This stem learns such local spectral shapes once, from
    every sample; the BatchNorm is folded into the convolution at deployment.
    """

    def __init__(self, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(1, out_channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        """[batch, 1, freq, time] -> [batch, out_channels * freq, time] for the 1-D blocks."""
        z = self.conv(x)
        if hasattr(self, 'bn'):
            z = self.bn(z)
        return z.relu().flatten(1, 2)

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.training:
            raise RuntimeError('Call eval() before fusing BatchNorm running statistics')
        if not hasattr(self, 'bn'):
            return self
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        self.conv.weight.mul_(scale[:, None, None, None])
        self.conv.bias = nn.Parameter(self.bn.bias - self.bn.running_mean * scale)
        del self.bn
        return self


class FrequencyBranch(nn.Module):
    def __init__(self, band, feat_dim, n_classes, dropout, deploy=False, auxiliary=True,
                 in_channels=1, pool_size=4, stem_channels=0):
        super().__init__()
        self.in_channels, self.pool_size = in_channels, pool_size
        self.stem = SpectralStem(stem_channels) if stem_channels else None
        block = HFRepVGGBlock if band == 'high' else LFRepVGGBlock
        # HF preserves full resolution through the first two blocks (total /4).
        # LF downsamples earlier and aggregates longer contexts (total /8).
        strides = (1, 1, 2, 2) if band == 'high' else (2, 1, 2, 2)
        channels = (in_channels, 32, 32, 64, 128)
        self.blocks = nn.Sequential(*[
            block(channels[i], channels[i+1], stride, deploy)
            for i, stride in enumerate(strides)])
        # avg+max over ``pool_size`` time bins; 1 gives global pooling, i.e. features
        # that do not depend on when in the record a disturbance occurs.
        self.avg_pool = nn.AdaptiveAvgPool1d(pool_size)
        self.max_pool = nn.AdaptiveMaxPool1d(pool_size)
        self.features = nn.Sequential(nn.Flatten(), nn.Linear(128 * 2 * pool_size, feat_dim),
                                      nn.ReLU(), nn.Dropout(dropout))
        # The high-frequency branch may carry sparse transient/residual cues.
        # It can therefore contribute features without being forced to solve
        # the full 26-class task by itself.
        self.cls = nn.Linear(feat_dim, n_classes) if auxiliary else None

    def forward(self, x):
        if self.stem is not None:
            if x.ndim == 3:
                x = x.unsqueeze(1)  # [batch, freq, time] from the front-end
            if x.ndim != 4 or x.shape[1] != 1:
                raise ValueError('Expected [batch, 1, freq, time]')
            x = self.stem(x)
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(f'Expected [batch, time] or [batch, {self.in_channels}, time]')
        z = self.blocks(x)
        f = self.features(torch.cat([self.avg_pool(z), self.max_pool(z)], dim=1))
        return f, self.cls(f) if self.cls is not None else None


class FrequencyBranch2D(nn.Module):
    """FrequencyBranch reading a [batch, 1, freq, time] map: same recipes and strides.

    The convolutions also run across frequency, so a spectral-shape detector is
    learned once and shared by every frequency row instead of being re-learned
    per row.
    """

    def __init__(self, band, feat_dim, n_classes, dropout, deploy=False, auxiliary=True,
                 in_channels=1, pool_size=4, gradient_checkpointing=False, strides=None):
        super().__init__()
        self.in_channels = in_channels
        self.gradient_checkpointing = gradient_checkpointing
        strides = strides or ((1, 1, 2, 2) if band == 'high' else (2, 1, 2, 2))
        channels = (in_channels, 32, 32, 64, 128)
        self.blocks = nn.Sequential(*[
            RepVGGBlock2D(channels[i], channels[i+1], band, stride, deploy)
            for i, stride in enumerate(strides)])
        # avg+max over a pool_size x pool_size grid of frequency x time bins.
        self.avg_pool = nn.AdaptiveAvgPool2d(pool_size)
        self.max_pool = nn.AdaptiveMaxPool2d(pool_size)
        self.features = nn.Sequential(nn.Flatten(),
                                      nn.Linear(128 * 2 * pool_size * pool_size, feat_dim),
                                      nn.ReLU(), nn.Dropout(dropout))
        self.cls = nn.Linear(feat_dim, n_classes) if auxiliary else None

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f'Expected [batch, freq, time] or [batch, {self.in_channels}, freq, time]')
        for block in self.blocks:
            # Recomputing a block in backward keeps only its output alive: the dilated
            # 2-D branches otherwise need about 14 GiB for a batch of 256.
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False,
                               context_fn=lambda: (contextlib.nullcontext(), frozen_running_stats(block)))
            else:
                x = block(x)
        f = self.features(torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1))
        return f, self.cls(f) if self.cls is not None else None


class DualBranchRepVGG(nn.Module):
    """HF/LF RepVGG branches fused by input-dependent attention.

    Without a front-end both branches read the same waveform.  With one, a raw
    waveform is split first and each branch reads its own frequency range.
    """

    @staticmethod
    def branch_inputs(frontend):
        """Input channels each branch expects from the front-end."""
        return (1, 1) if frontend is None else frontend.channels

    @classmethod
    def make_branch(cls, band, feat_dim, n_classes, dropout, deploy, auxiliary,
                    in_channels, pool_size, stem_channels=0):
        """Build one branch; subclasses override this to change how a band is read."""
        return FrequencyBranch(band, feat_dim, n_classes, dropout, deploy, auxiliary=auxiliary,
                               in_channels=in_channels, pool_size=pool_size, stem_channels=stem_channels)

    def __init__(self, feat_dim=192, n_classes=27, dropout=0.25, deploy=False,
                 high_auxiliary=True, frontend=None, pool_size=4, stem_channels=0):
        super().__init__()
        self.frontend = frontend
        low_channels, high_channels = self.branch_inputs(frontend)
        if stem_channels:
            if frontend is None:
                raise ValueError('stem_channels needs a front-end')
            low_channels, high_channels = stem_channels * low_channels, stem_channels * high_channels
        self.low = self.make_branch('low', feat_dim, n_classes, dropout, deploy, True,
                                    low_channels, pool_size, stem_channels)
        self.high = self.make_branch('high', feat_dim, n_classes, dropout, deploy, high_auxiliary,
                                     high_channels, pool_size, stem_channels)
        self.fusion = AttentionFusion(feat_dim)
        self.fusion_fc = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim),
                                       nn.ReLU(), nn.Dropout(dropout), nn.LayerNorm(feat_dim))
        self.final_cls = nn.Linear(feat_dim, n_classes)

    def forward(self, x_low, x_high=None):
        """Two branch inputs, or a single raw waveform that the front-end splits."""
        if x_high is None:
            if self.frontend is None:
                x_high = x_low
            else:
                x_low, x_high = self.frontend(x_low)
        f_l, y_l = self.low(x_low)
        f_h, y_h = self.high(x_high)
        f, weights = self.fusion(f_l, f_h)
        f = self.fusion_fc(f)
        return dict(logits=self.final_cls(f), low_logits=y_l, high_logits=y_h,
                    att=weights, fused=f)

    def switch_to_deploy(self):
        if self.training:
            raise RuntimeError('Call eval() before deployment conversion')
        for module in list(self.modules()):
            if isinstance(module, (RepVGGBlock, RepVGGBlock2D, SpectralStem)):
                module.switch_to_deploy()
        return self


class DualBranchRepVGG2D(DualBranchRepVGG):
    """DualBranchRepVGG whose branches convolve over the front-end's time-frequency map.

    Meant for a scalogram front-end: the fusion, auxiliary heads and deployment
    conversion are those of the 1-D model.  Frequency rows are a spatial axis
    here, so both branches take a single input channel.  Blocks are recomputed
    in backward (gradient checkpointing) and cudnn autotuning is left off,
    because its probing algorithms need workspaces beyond an 8 GiB GPU.
    """
    cudnn_benchmark = False

    @staticmethod
    def branch_inputs(frontend):
        return 1, 1

    @classmethod
    def make_branch(cls, band, feat_dim, n_classes, dropout, deploy, auxiliary,
                    in_channels, pool_size, stem_channels=0):
        return FrequencyBranch2D(band, feat_dim, n_classes, dropout, deploy, auxiliary=auxiliary,
                                 in_channels=in_channels, pool_size=pool_size,
                                 gradient_checkpointing=True)


# (frequency, time) strides of the 2-D spectral branch.  Rows are read at full
# resolution by the first block and then pooled 60 -> 30 -> 15 -> 8; time
# resolution goes 1.25 ms -> 2.5 ms -> 5 ms -> 10 ms, the schedule the 2-D
# control reaches with its stem and max-pools.
SPECTRAL_HF_STRIDES = ((1, 2), (2, 2), (2, 2), (2, 2))


class DualBranchRepVGGSpectral(DualBranchRepVGG):
    """Envelope branch in 1-D, spectral-event branch in 2-D.

    With a scalogram split just above the fundamental, the rows of the
    fundamental and its modulation sidebands go through the unchanged 1-D LF
    blocks, while everything above them (harmonics, interharmonic tones,
    transients, notches) goes through HF blocks that also convolve across
    frequency, so a spectral-peak detector is learned once for every row.
    The HF blocks are recomputed in backward (their saved activations do not
    fit an 8 GiB GPU otherwise) and cudnn autotuning stays off.
    """
    cudnn_benchmark = False

    @classmethod
    def make_branch(cls, band, feat_dim, n_classes, dropout, deploy, auxiliary,
                    in_channels, pool_size, stem_channels=0):
        if band == 'low':
            return FrequencyBranch('low', feat_dim, n_classes, dropout, deploy, auxiliary=auxiliary,
                                   in_channels=in_channels, pool_size=pool_size)
        return FrequencyBranch2D('high', feat_dim, n_classes, dropout, deploy, auxiliary=auxiliary,
                                 pool_size=pool_size, strides=SPECTRAL_HF_STRIDES,
                                 gradient_checkpointing=True)
