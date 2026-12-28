"""Fixed Morlet scalogram front-end shared by the dual-branch model and the 2-D control."""
import numpy as np
import torch
from torch import nn


class MorletScalogram(nn.Module):
    """|CWT| of raw waveforms on log-spaced scales (Torrence & Compo, 1998).

    ``omega0`` is the Morlet width, as a scalar or as one value per row (see
    ``band_omega0``).
    """

    def __init__(self, n_samples=1280, fs=6400.0, n_freqs=96, fmin=20.0, fmax=3000.0,
                 omega0=8.0, time_stride=4):
        super().__init__()
        if n_samples % time_stride:
            raise ValueError('time_stride must divide the signal length')
        self.n_samples, self.time_stride, self.n_freqs = int(n_samples), int(time_stride), int(n_freqs)
        freqs = np.geomspace(fmin, fmax, n_freqs)
        omega0 = np.broadcast_to(np.asarray(omega0, dtype=float), freqs.shape)  # a read-only view
        scales = omega0 / (2 * np.pi * freqs)  # seconds
        omega = 2 * np.pi * np.fft.fftfreq(n_samples, d=1.0 / fs)  # angular frequency per DFT bin
        # Unit-energy Morlet; analytic, so non-positive frequencies carry nothing.
        spectrum = (np.sqrt(2 * np.pi * scales[:, None] * fs) * np.pi ** -0.25
                    * np.exp(-(scales[:, None] * omega[None, :] - omega0[:, None]) ** 2 / 2))
        spectrum[:, omega <= 0] = 0.0
        self.register_buffer('spectrum', torch.from_numpy(spectrum).to(torch.float32))
        self.register_buffer('freqs', torch.from_numpy(freqs).to(torch.float32))
        self.register_buffer('omega0', torch.from_numpy(np.array(omega0)).to(torch.float32))

    def forward(self, x):
        """Return the scalogram of raw waveforms [batch, time] as [batch, freq, time]."""
        # A fixed transform without parameters: nothing here needs to be kept for backward.
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.fft(x.float(), dim=-1)
            wavelet = torch.fft.ifft(spectrum[:, None, :] * self.spectrum, dim=-1)
            return wavelet.abs()[..., ::self.time_stride]


def band_omega0(n_freqs=96, fmin=20.0, fmax=3000.0, band_hz=None, omega0=32.0, base=8.0,
                envelope_hz=None, envelope_omega0=8.0):
    """Morlet width per row: ``omega0`` inside ``band_hz``, ``envelope_omega0`` below
    ``envelope_hz``, ``base`` elsewhere.

    At the default width a strong harmonic leaks more than half of its amplitude
    onto the row of a tone 25 Hz away, so an interharmonic of 0.005-0.019 next to
    a harmonic of 0.04-0.12 is buried under it.  A wider wavelet tells the two
    apart and only costs time resolution, which stationary tones do not need.

    Flicker is the opposite trade: it is a 5-20 Hz amplitude modulation of the
    fundamental, and the 25 ms window of the default width at 50 Hz leaves 28%
    of a 10 Hz modulation and 6% of a 15 Hz one.  A narrower wavelet on the
    rows below the split keeps the modulation; the third harmonic at 150 Hz is
    still far outside such a row's passband.
    """
    freqs = np.geomspace(fmin, fmax, n_freqs)
    width = np.full(n_freqs, float(base))
    if envelope_hz is not None:
        width[freqs < envelope_hz] = float(envelope_omega0)
    if band_hz is None:
        return width
    inside = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not inside.any():
        raise ValueError('band_hz must contain at least one row')
    width[inside] = float(omega0)
    return width


def fit_log_normalization(scalogram, x, log_mean, log_std, batch_size=256):
    """Per-frequency mean/std of the log scalogram, estimated on training waveforms."""
    total, total_sq, count = 0.0, 0.0, 0
    for start in range(0, len(x), batch_size):
        z = torch.log1p(scalogram(x[start:start + batch_size])).double()
        total, total_sq = total + z.sum(dim=(0, 2)), total_sq + (z ** 2).sum(dim=(0, 2))
        count += z.shape[0] * z.shape[2]
    mean = total / count
    std = (total_sq / count - mean ** 2).clamp_min(0).sqrt().clamp_min(1e-6)
    log_mean.copy_(mean[:, None].float())
    log_std.copy_(std[:, None].float())


class ScalogramSplit(nn.Module):
    """Standardized log scalogram split into low- and high-frequency rows.

    The rows below ``split_hz`` go to the low-frequency branch and the rest to
    the high-frequency branch, which is the split DualBranchRepVGG is designed for.
    ``split_hz=None`` hands the whole scalogram to both branches instead.
    With ``contrast`` every row is followed by its second difference across
    frequency, a row-independent "isolated spectral peak" cue: a 1-D branch owns
    one weight set per row and otherwise has to re-learn a peak detector for
    every row where a tone can appear.
    ``tone_band_hz`` gives the rows of such a band a wider wavelet
    (``tone_band_omega0``); the other rows keep the default width.
    ``envelope_omega0`` is the width of the rows below the split, where the
    fundamental's amplitude modulation lives.
    The transform itself is periodic in time, so the circular time-shift
    augmentation shifts the scalogram instead of smearing it.
    """

    def __init__(self, n_samples=1280, fs=6400.0, n_freqs=96, fmin=20.0, fmax=3000.0,
                 split_hz=400.0, time_stride=4, contrast=False, tone_band_hz=None, tone_band_omega0=32.0,
                 envelope_omega0=8.0):
        super().__init__()
        self.scalogram = MorletScalogram(n_samples, fs, n_freqs, fmin, fmax,
                                         omega0=band_omega0(n_freqs, fmin, fmax, tone_band_hz, tone_band_omega0,
                                                            envelope_hz=split_hz, envelope_omega0=envelope_omega0),
                                         time_stride=time_stride)
        self.split_hz, self.contrast = split_hz, contrast
        self.n_low = self.scalogram.n_freqs if split_hz is None else int((self.scalogram.freqs < split_hz).sum())
        if split_hz is not None and not 0 < self.n_low < self.scalogram.n_freqs:
            raise ValueError('split_hz must fall inside the frequency range')
        self.register_buffer('log_mean', torch.zeros(self.scalogram.n_freqs, 1))
        self.register_buffer('log_std', torch.ones(self.scalogram.n_freqs, 1))

    @property
    def channels(self):
        per_row = 2 if self.contrast else 1
        if self.split_hz is None:
            return per_row * self.scalogram.n_freqs, per_row * self.scalogram.n_freqs
        return per_row * self.n_low, per_row * (self.scalogram.n_freqs - self.n_low)

    @torch.no_grad()
    def fit_normalization(self, x):
        fit_log_normalization(self.scalogram, x, self.log_mean, self.log_std)

    def forward(self, x):
        z = (torch.log1p(self.scalogram(x)) - self.log_mean) / self.log_std
        if self.contrast:
            peak = z[:, 1:-1] - 0.5 * (z[:, 2:] + z[:, :-2])
            # Edges take their only neighbour's contrast.
            peak = torch.cat([peak[:, :1], peak, peak[:, -1:]], dim=1)
            z = torch.stack([z, peak], dim=2).flatten(1, 2)  # row, its contrast, next row, ...
        if self.split_hz is None:
            return z, z
        return z[:, :self.channels[0]], z[:, self.channels[0]:]
