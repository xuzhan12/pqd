import numpy as np
from scipy.stats import kurtosis, skew


def _spectral_feats(x, fs):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    p = np.abs(X) ** 2 + 1e-12
    pn = p / np.sum(p)

    centroid = np.sum(f * pn)
    spread = np.sqrt(np.sum(((f - centroid) ** 2) * pn))
    entropy = -np.sum(pn * np.log(pn + 1e-12))
    flatness = np.exp(np.mean(np.log(p + 1e-12))) / (np.mean(p) + 1e-12)
    csum = np.cumsum(pn)
    rolloff85 = f[min(np.searchsorted(csum, 0.85), len(f) - 1)]
    rolloff95 = f[min(np.searchsorted(csum, 0.95), len(f) - 1)]
    peak_freq = f[np.argmax(p)]
    band_edges = [0, 100, 300, 700, fs / 2]
    band_energy = []
    for i in range(len(band_edges) - 1):
        m = (f >= band_edges[i]) & (f < band_edges[i + 1])
        band_energy.append(np.sum(pn[m]))
    return np.array([centroid, spread, entropy, flatness, rolloff85, rolloff95, peak_freq, *band_energy], dtype=np.float32)


def _time_feats(x):
    rms = np.sqrt(np.mean(x ** 2))
    abs_mean = np.mean(np.abs(x)) + 1e-12
    peak = np.max(np.abs(x)) + 1e-12
    crest = peak / (rms + 1e-12)
    shape = rms / abs_mean
    impulse = peak / abs_mean
    p2p = np.max(x) - np.min(x)
    zc = np.mean(np.diff(np.signbit(x)).astype(np.float32))
    diff = np.diff(x)
    wl = np.sum(np.abs(diff))
    return np.array([
        x.mean(), x.std(), rms, np.sum(x ** 2), skew(x), kurtosis(x, fisher=False),
        crest, shape, impulse, p2p, zc, wl
    ], dtype=np.float32)


def extract_branch_features(imfs_group, fs):
    x = np.sum(imfs_group, axis=0)
    return np.concatenate([_time_feats(x), _spectral_feats(x, fs)]).astype(np.float32)


def fuse_low_high_features(low_feat, high_feat):
    ratio = (low_feat + 1e-6) / (high_feat + 1e-6)
    diff = low_feat - high_feat
    return np.concatenate([low_feat, high_feat, diff, ratio], axis=0).astype(np.float32)
