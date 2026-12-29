"""Evaluate the frozen classifier on the four official SNR conditions."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import frozen_context as frozen, nested_context as ctx
from snr_benchmark.data import noisy_split

OUT = Path("experiments/frozen_context26_snr")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence(42).spawn(3)[2])
    y = rng.permutation(np.repeat(np.arange(26), 300))
    time = np.arange(4*ctx.N)/ctx.FS
    clean = np.stack([ctx.waveform(ctx.RECIPES[k], rng, time) for k in y])
    evaluate, bases = ctx.frozen_short(), frozen.notch_harmonic.bank()
    report = dict(device=torch.cuda.get_device_name(), split="test", results={})
    for db in (20, 30, 40, None):
        condition = "clean" if db is None else f"{db}dB"
        x = clean.copy()
        if db is not None:
            root = np.random.SeedSequence([42, 2, db*10])
            for j, seed in enumerate([root, *root.spawn(3)]):
                block = x[:, j*ctx.N:(j+1)*ctx.N]
                block[:] = ctx.add_noise(block, db, np.random.default_rng(seed))
        ref, labels = noisy_split(ctx.DEFAULT_DATA_DIR, "test", condition, 42)
        np.testing.assert_array_equal(y, labels)
        np.testing.assert_array_equal(x[:, :ctx.N], ref)
        pred = frozen.predict(x, evaluate, bases)
        if db == 20:
            with np.load(frozen.OUT/"test.npz") as saved:
                np.testing.assert_array_equal(pred, saved["y_pred"])
        np.savez_compressed(OUT/f"{condition}.npz", y_true=y, y_pred=pred)
        report["results"][condition] = dict(correct=int(sum(pred==y)), n=len(y))
        print(condition, report["results"][condition], flush=True)
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
