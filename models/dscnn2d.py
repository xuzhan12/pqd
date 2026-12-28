"""2-D deep scalogram CNN (2D-DSCNN).

The raw waveform is mapped to a fixed Morlet continuous-wavelet scalogram,
which a VGG-style 2-D CNN classifies.  The transform is periodic in time, so
the circular time-shift augmentation used for every model shifts the scalogram
instead of smearing it.
"""
import torch
from torch import nn

from models.scalogram import MorletScalogram, fit_log_normalization


class DSCNN2D(nn.Module):
    """Strided stem, three VGG-style blocks, global pooling and a linear head."""

    def __init__(self, n_classes, n_samples=1280, fs=6400.0, n_freqs=96, feat_dim=192, dropout=0.25,
                 omega0=8.0):
        super().__init__()
        self.scalogram = MorletScalogram(n_samples, fs, n_freqs, omega0=omega0)
        self.register_buffer('log_mean', torch.zeros(n_freqs, 1))
        self.register_buffer('log_std', torch.ones(n_freqs, 1))

        def conv(cin, cout, kernel=3, stride=1):
            return [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                    nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

        # 96 x 320 scalogram -> 48 x 160 -> 24 x 80 -> 12 x 40 -> 6 x 20.
        self.features = nn.Sequential(
            *conv(1, 32, 5, 2), nn.MaxPool2d(2),
            *conv(32, 64), *conv(64, 64), nn.MaxPool2d(2),
            *conv(64, 128), *conv(128, 128), nn.MaxPool2d(2),
            *conv(128, 256))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(512, feat_dim),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.cls = nn.Linear(feat_dim, n_classes)

    @torch.no_grad()
    def fit_normalization(self, x):
        """Per-frequency mean/std of the log scalogram, estimated on training waveforms."""
        fit_log_normalization(self.scalogram, x, self.log_mean, self.log_std)

    def forward(self, x):
        if x.ndim == 3:
            x = x.squeeze(1)
        z = torch.log1p(self.scalogram(x))
        z = ((z - self.log_mean) / self.log_std).unsqueeze(1)
        z = self.features(z)
        z = torch.cat([self.avg_pool(z), self.max_pool(z)], dim=1)
        return self.cls(self.proj(z))
