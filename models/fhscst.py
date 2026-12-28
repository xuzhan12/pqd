"""FHSCST peak rows mapped to the fixed frequency grid of the 26-class benchmark."""
import torch
from torch import nn
from torch.nn import functional as F


class FastHannRows(nn.Module):
    def __init__(self, freqs, n_samples=1280, fs=6400):
        super().__init__()
        self.register_buffer("freqs", freqs.clone())
        self.fs = fs
        self.n_freqs = len(freqs)
        windows = []
        for base_length in (65, 160):
            length = round(base_length * fs / 3200)
            hann = torch.hann_window(length, periodic=True, dtype=torch.float64)
            response = torch.fft.fft(hann, n=n_samples).square()
            kernel = torch.fft.ifft(response).real.roll(-length)
            windows.append(torch.fft.fft(kernel / kernel.sum()).real.float())
        self.register_buffer("windows", torch.stack(windows))
        self.register_buffer("bins", torch.arange(n_samples))

    @torch.no_grad()
    def forward(self, x):
        spectrum = torch.fft.fft(x.float())
        power = spectrum[:, :x.shape[1] // 2 + 1].abs().unsqueeze(1)
        for _ in range(5):
            power = F.avg_pool1d(power, 5, stride=1, padding=2)
        amp = power[:, 0]
        peaks = (amp > amp.amax(1, keepdim=True) * 0.007)
        peaks &= (amp > amp.roll(1, 1)) & (amp > amp.roll(-1, 1))
        hz = self.bins[:amp.shape[1]] * (self.fs / x.shape[1])
        batch, k = torch.where(peaks & (hz >= self.freqs[0]) & (hz <= self.freqs[-1]))
        mid = ((hz[k] >= 130) & (hz[k] <= 400)).long()
        shifted = (self.bins[None] + k[:, None]) % x.shape[1]
        output = x.new_zeros(len(x) * self.n_freqs, x.shape[1] // 4)
        if k.numel():
            rows = torch.fft.ifft(spectrum[batch[:, None], shifted] * self.windows[mid]).abs()[:, ::4]
            nearest = (hz[k, None].log() - self.freqs.log()).abs().argmin(1)
            index = batch * self.n_freqs + nearest
            output.scatter_reduce_(0, index[:, None].expand_as(rows), rows, reduce="amax")
        return output.reshape(len(x), self.n_freqs, -1)
