"""Generate the clean 26-class research dataset with NumPy. Run this file directly."""
import json
from pathlib import Path

import numpy as np


FS, F0, N, SEED = 6400, 50, 1280, 42
NAMES = ('normal', 'sag', 'swell', 'interruption', 'harmonics',
         'voltage_fluctuation', 'oscillatory_transient', 'impulsive_transient',
         'notching', 'interharmonics')
# Compound labels are experimental recipes, with at most one RMS event per label.
RECIPES = [()] + [(i,) for i in range(1, 10)] + [
    (1, 4), (2, 5), (3, 7), (1, 6), (2, 8), (4, 5), (4, 9), (5, 8),
    (1, 4, 5), (2, 4, 6), (3, 5, 7), (1, 8, 9), (4, 5, 8),
    (1, 4, 5, 6), (2, 4, 8, 9), (3, 4, 5, 7)]


def waveform(kinds, rng, t):
    theta = 2 * np.pi * F0 * t + rng.uniform(0, 2 * np.pi)
    x = np.sin(theta)  # Nominal peak = 1; RMS-event levels are ratios to nominal RMS.
    start = rng.uniform(.025, .075)
    duration = rng.uniform(.04, .10)  # 2 to 5 fundamental cycles.
    u = t - start - duration / 2  # Local transients start inside the RMS event.
    if 4 in kinds:
        for order, amplitude in [(3, rng.uniform(.04, .12)), (5, rng.uniform(.02, .07))]:
            x += amplitude * np.sin(order * theta + rng.uniform(0, 2*np.pi))
    if 9 in kinds:
        freq = rng.choice([175, 225, 275, 325])
        x += rng.uniform(.005, .019) * np.sin(2*np.pi*freq*t + rng.uniform(0, 2*np.pi))
    if 8 in kinds:
        # A narrow periodic depression towards zero each half cycle.
        notch = abs(theta % np.pi - rng.uniform(.7, 2.3)) < rng.uniform(.05, .14)
        x[notch] *= rng.uniform(.35, .75)
    if 5 in kinds:
        x *= 1 + rng.uniform(.01, .06) * np.sin(2*np.pi*rng.uniform(5, 20)*t + rng.uniform(0, 2*np.pi))
    for kind, limits in [(1, (.15, .85)), (2, (1.15, 1.7)), (3, (.01, .08))]:
        if kind in kinds:
            x[(t >= start) & (t < start + duration)] *= rng.uniform(*limits)
    if 6 in kinds:
        tau = rng.uniform(.001, .004)
        m = (u >= 0) & (u < 5*tau)
        x[m] += rng.uniform(.15, .7)*np.exp(-u[m]/tau)*np.sin(2*np.pi*rng.uniform(500, 1200)*u[m])
    if 7 in kinds:
        # Sample-resolved unidirectional millisecond pulse.
        width = rng.uniform(.002, .005)
        m = (u >= 0) & (u < width)
        rise = 1/FS
        x[m] += rng.choice([-1, 1])*rng.uniform(.3, 1.2)*np.minimum(u[m]/rise, (width-u[m])/(width-rise))
    return x.astype(np.float32)


def main():
    output = Path(__file__).resolve().parent / 'ieee1159_26_seed42'
    output.mkdir(exist_ok=False)  # Protect previously generated data.
    t = np.arange(N) / FS
    counts = {'train': 900, 'val': 300, 'test': 300}
    for (split, count), seed in zip(counts.items(), np.random.SeedSequence(SEED).spawn(3)):
        rng = np.random.default_rng(seed)
        y = rng.permutation(np.repeat(np.arange(len(RECIPES)), count))
        x = np.stack([waveform(RECIPES[label], rng, t) for label in y])
        np.save(output / f'X_{split}.npy', x)
        np.save(output / f'y_{split}.npy', y)
    metadata = dict(label_schema='ieee1159_26_clean_v1', reference='IEEE Std 1159-2019 Table 2',
                    fs=FS, fundamental_hz=F0, signal_length=N, seed=SEED,
                    nominal_peak=1, added_noise=False, samples_per_class=1500,
                    split_per_class=counts, class_names=['+'.join(NAMES[i] for i in ks)
                    if ks else 'normal' for ks in RECIPES])
    (output / 'dataset_stats.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
