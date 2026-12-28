"""Prepare the 26-class NCME cache. Cache keys include waveform and solver hashes."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from models import ncme
from snr_benchmark.data import DEFAULT_DATA_DIR, SPLITS, noisy_split, sha256

ROOT = Path("experiments/paper_frontends26_seed42")


def extract_batch(waves):
    return list(zip(*(ncme.extract(wave) for wave in waves)))


def cache_path(condition, split, x):
    solver = hashlib.sha256(Path(ncme.__file__).read_bytes()).hexdigest()[:12]
    return ROOT / condition / "cache" / f"{split}_{solver}_{sha256(x)[:16]}.npz"


def prepare(condition, workers):
    with ProcessPoolExecutor(workers) as pool:
        for split in SPLITS:
            x, _ = noisy_split(DEFAULT_DATA_DIR, split, condition, 42)
            dest = cache_path(condition, split, x)
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            batches = (x[i:i+64] for i in range(0, len(x), 64))
            modes, counts = [], []
            for batch, iterations in pool.map(extract_batch, batches):
                modes.extend(batch)
                counts.extend(iterations)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, mode=np.stack(modes), iterations=counts)
            tmp.replace(dest)
            print(condition, split, len(x), "iteration cap fraction", np.mean(np.array(counts)==80), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--conditions", nargs="+", default=["20dB","30dB","40dB","clean"])
    args = parser.parse_args()
    for condition in args.conditions:
        prepare(condition, args.workers)
