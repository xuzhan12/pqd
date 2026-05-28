import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from config import CFG


def set_seed(seed=42):
    np.random.seed(seed)


def base_signal(t, f=50.0, phase=0.0):
    return np.sin(2 * np.pi * f * t + phase)


def apply_window_scale(x, t, scale=0.7, start=0.05, end=0.12):
    y = x.copy()
    m = (t >= start) & (t <= end)
    y[m] = scale * y[m]
    return y


def pqd_single(kind, t):
    x = base_signal(t, phase=np.random.uniform(0, 2 * np.pi))
    s, e = np.random.uniform(0.02, 0.12), np.random.uniform(0.13, 0.18)
    if s > e:
        s, e = e - 0.02, e
    if kind == 1:  # sag
        x = apply_window_scale(x, t, np.random.uniform(0.1, 0.9), s, e)
    elif kind == 2:  # swell
        x = apply_window_scale(x, t, np.random.uniform(1.1, 1.8), s, e)
    elif kind == 3:  # interruption
        x = apply_window_scale(x, t, np.random.uniform(0.0, 0.1), s, e)
    elif kind == 4:  # harmonics
        x = x + 0.2 * np.sin(2 * np.pi * 150 * t + np.random.rand()) + 0.1 * np.sin(2 * np.pi * 250 * t)
    elif kind == 5:  # flicker
        fm, m = np.random.uniform(5, 20), np.random.uniform(0.05, 0.2)
        x = (1 + m * np.sin(2 * np.pi * fm * t)) * x
    elif kind == 6:  # oscillatory transient
        ts = np.random.uniform(0.03, 0.16)
        tau = np.random.uniform(0.005, 0.03)
        ft = np.random.uniform(300, 1200)
        trans = np.exp(-(t - ts) / tau) * np.sin(2 * np.pi * ft * (t - ts))
        trans[t < ts] = 0
        x = x + np.random.uniform(0.2, 0.8) * trans
    elif kind == 7:  # impulsive transient
        idx = np.random.randint(50, len(t) - 50)
        width = np.random.randint(2, 10)
        amp = np.random.uniform(1.0, 3.0)
        x[idx:idx + width] += amp
    elif kind == 8:  # notch
        idx = np.random.randint(60, len(t) - 60)
        width = np.random.randint(4, 20)
        x[idx:idx + width] -= np.sign(x[idx:idx + width]) * np.random.uniform(0.5, 1.2)
    elif kind == 9:  # spike
        idx = np.random.randint(50, len(t) - 50)
        x[idx] += np.random.uniform(2.0, 4.0)
    elif kind == 10:  # sag+h
        x = apply_window_scale(x, t, np.random.uniform(0.1, 0.8), s, e)
        x = x + 0.2 * np.sin(2 * np.pi * 150 * t) + 0.1 * np.sin(2 * np.pi * 250 * t)
    return x


COMPOSITES = [
    (1, 4), (2, 5), (1, 6), (4, 5), (1, 8), (2, 9), (3, 7), (2, 6),
    (1, 5), (2, 4), (3, 8), (6, 9), (5, 7), (4, 8), (1, 7), (2, 8)
]


def add_noise_snr(x, snr_db):
    p = np.mean(x ** 2)
    npow = p / (10 ** (snr_db / 10))
    return x + np.random.normal(0, np.sqrt(npow), size=x.shape)


def generate_dataset(save_csv=False):
    set_seed(CFG.seed)
    t = np.arange(CFG.n_points) / CFG.fs
    xs, ys, snrs = [], [], []

    for c in range(CFG.n_classes):
        for _ in range(CFG.samples_per_class):
            if c == 0:
                sig = base_signal(t, phase=np.random.uniform(0, 2 * np.pi))
            elif 1 <= c <= 10:
                sig = pqd_single(c, t)
            else:
                k1, k2 = COMPOSITES[c - 11]
                sig1 = pqd_single(k1, t)
                sig2 = pqd_single(k2, t)
                w = np.random.uniform(0.35, 0.65)
                sig = w * sig1 + (1.0 - w) * sig2
                # Keep composite amplitude in reasonable range to avoid class overlap by clipping artifacts
                sig = sig / (np.max(np.abs(sig)) + 1e-12) * np.random.uniform(0.9, 1.1)
            snr = np.random.uniform(CFG.snr_min, CFG.snr_max)
            sig = add_noise_snr(sig, snr)
            xs.append(sig.astype(np.float32))
            ys.append(c)
            snrs.append(snr)

    X, y, snr_arr = np.array(xs), np.array(ys), np.array(snrs)

    X_temp, X_test, y_temp, y_test, s_temp, s_test = train_test_split(
        X, y, snr_arr, test_size=0.2, stratify=y, random_state=CFG.seed
    )
    X_train, X_val, y_train, y_val, s_train, s_val = train_test_split(
        X_temp, y_temp, s_temp, test_size=0.25, stratify=y_temp, random_state=CFG.seed
    )

    os.makedirs(CFG.data_dir, exist_ok=True)
    for name, a, b, c in [
        ("train", X_train, y_train, s_train),
        ("val", X_val, y_val, s_val),
        ("test", X_test, y_test, s_test),
    ]:
        np.save(f"{CFG.data_dir}/X_{name}.npy", a)
        np.save(f"{CFG.data_dir}/y_{name}.npy", b)
        np.save(f"{CFG.data_dir}/snr_{name}.npy", c)
    if save_csv:
        np.savetxt(f"{CFG.data_dir}/train.csv", np.c_[X_train, y_train], delimiter=",")

    stats = {
        "n_classes": int(CFG.n_classes),
        "samples_per_class": int(CFG.samples_per_class),
        "total_samples": int(len(y)),
        "signal_length": int(CFG.n_points),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "val_shape": [int(X_val.shape[0]), int(X_val.shape[1])],
        "test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
    }
    with open(f"{CFG.data_dir}/dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return X, y


if __name__ == "__main__":
    X, y = generate_dataset(save_csv=False)
    print("Generated", X.shape, y.shape)
    print("Saved dataset stats to", f"{CFG.data_dir}/dataset_stats.json")
