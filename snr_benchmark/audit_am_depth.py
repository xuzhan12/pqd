"""Audit validation predictions by latent AM depth after classification."""
import json
from pathlib import Path

import numpy as np

from data.generate_ieee1159_26 import FS, N, RECIPES, SEED, waveform


class DepthRecorder:
    def __init__(self, rng):
        self.rng = rng
        self.choice = rng.choice
        self.depth = 0.

    def uniform(self, low, high):
        value = self.rng.uniform(low, high)
        if (low, high) == (.01, .06):
            self.depth = value
        return value


def main():
    base = Path("experiments/full_tone26_20db")
    data = Path("data/ieee1159_26_seed42")
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(3)[1])
    labels = rng.permutation(np.repeat(np.arange(len(RECIPES)), 300))
    ref = np.load(data / "X_val.npy", mmap_mode="r")
    with np.load(base / "val.npz") as predictions:
        np.testing.assert_array_equal(labels, predictions["y_true"])
        pred = predictions["y_pred"]
    recorder = DepthRecorder(rng)
    t = np.arange(N) / FS
    depths = []
    for label, row in zip(labels, ref):
        recorder.depth = 0.
        np.testing.assert_array_equal(waveform(RECIPES[label], recorder, t), row)
        depths.append(recorder.depth)
    depth = np.array(depths)
    am = np.array([5 in recipe for recipe in RECIPES])
    np.testing.assert_array_equal(depth > 0, am[labels])
    report = {"split": "validation", "correct": int(sum(labels == pred)),
              "n": len(labels), "false_positive": int(sum(~am[labels] & am[pred])),
              "without_am": int(sum(~am[labels])),
              "am_only_errors": sum(set(RECIPES[i]) ^ set(RECIPES[j]) == {5}
                                    for i, j in zip(labels, pred)), "bins": []}
    for lo, hi in [(1, 2), (2, 3), (3, 4), (4, 6)]:
        mask = (depth >= lo/100) & (depth < hi/100)
        report["bins"].append(dict(lower_percent=lo, upper_percent=hi,
                                   n=int(mask.sum()), missed=int(sum(mask & ~am[pred]))))
    output = base / "val_am_depth.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output.read_text())


if __name__ == "__main__":
    main()
