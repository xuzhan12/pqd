"""Seeded Gaussian noise on the clean IEEE 1159 26-class waveforms."""
import hashlib
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path('data/ieee1159_26_seed42')
CONDITIONS = ('clean', '40dB', '30dB', '20dB')
SPLITS = {'train': 0, 'val': 1, 'test': 2}


def snr_db(condition):
    if condition == 'clean':
        return None
    if not condition.endswith('dB'):
        raise ValueError(f'Unknown condition {condition!r}')
    return float(condition[:-2])


def add_noise(clean, snr, rng):
    """IID Gaussian noise at the target SNR relative to each sample's own power,
    the same convention as data/generate_data_v2.add_noise_snr."""
    x = np.asarray(clean, dtype=np.float64)
    power = (x ** 2).mean(axis=1, keepdims=True)
    if not np.isfinite(power).all() or (power <= 0).any():
        raise ValueError('Every sample needs finite nonzero power')
    return (x + rng.normal(size=x.shape) * np.sqrt(power * 10 ** (-snr / 10))).astype(np.float32)


def load_split(data_dir, split):
    data_dir = Path(data_dir)
    # NumPy's default integer is 32-bit on Windows; the loss needs int64 labels.
    return np.load(data_dir / f'X_{split}.npy'), np.load(data_dir / f'y_{split}.npy').astype(np.int64)


def noisy_split(data_dir, split, condition, seed=42):
    """Waveforms of one split under one noise condition; identical for every model."""
    x, y = load_split(data_dir, split)
    snr = snr_db(condition)
    if snr is None:
        return x, y
    rng = np.random.default_rng([seed, SPLITS[split], int(snr * 10)])
    return add_noise(x, snr, rng), y


def sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
