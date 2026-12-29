"""Recalibrate short-window AM sideband evidence within matched class pairs."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import full_tone, notch_sideband, step_am
from snr_benchmark.coherent_likelihood import marginal, noisy_split, DEFAULT_DATA_DIR
from snr_benchmark.nested_context import N, RECIPES
from snr_benchmark import nested_context as ctx


def evidence(x, label):
    if label in (0, 4):
        return marginal(x, label == 4)[:, 2]
    if label == 8:
        return notch_sideband.notch_llr(x)
    return step_am.evidence(x, RECIPES[label])


def main():
    out = Path("experiments/short_am_calibration26_20db")
    out.mkdir(parents=True, exist_ok=True)
    cuts = {}
    report = dict(device=torch.cuda.get_device_name(), cuts=cuts, fresh_seed=20270103)
    for split in ("val", "test", "fresh"):
        if split == "fresh":
            ctx.AUDIT_SEED = report["fresh_seed"]
            x, y = ctx.records(split)
        else:
            x, y = noisy_split(DEFAULT_DATA_DIR, split, "20dB", 42)
        with np.load(full_tone.OUT / f"{split}.npz") as data:
            np.testing.assert_array_equal(y, data["y_true"])
            old = data["y_pred"]
        pred = old.copy()
        for a, b in [(0, 5), (4, 15), (8, 17), (2, 11), (10, 18), (12, 20)]:
            idx = np.flatnonzero((old == a) | (old == b))
            wave = torch.from_numpy(x[idx, :N])
            score = torch.cat([evidence(w.cuda(), a) for w in wave.split(48)]).cpu().numpy()
            if split == "val":
                best = int(sum(old[idx] == y[idx]))
                cuts[a] = None
                for cut in (0., -.25, .25, -.5, .5, -1., 1.):
                    hits = int(sum(np.where(score > cut, b, a) == y[idx]))
                    if hits > best:
                        best, cuts[a] = hits, cut
            if cuts[a] is not None:
                pred[idx] = np.where(score > cuts[a], b, a)
        report[split] = dict(n=len(y), prior=int(sum(old == y)), correct=int(sum(pred == y)),
                             gained=int(sum((pred == y) & (old != y))),
                             lost=int(sum((pred != y) & (old == y))))
        np.savez_compressed(out / f"{split}.npz", y_true=y, y_pred=pred)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
