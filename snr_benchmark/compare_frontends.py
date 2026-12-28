"""Compare matched predictions from completed 26-class front-end runs."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from snr_benchmark.data import CONDITIONS

ROOT = Path("experiments/paper_frontends26_seed42")
BASE = Path("experiments/ieee1159_26_snr")


def compare(base, new):
    baseline, result = [json.loads((p/"metrics.json").read_text(encoding="utf8"))
                        for p in (base, new)]
    if baseline["data_sha256"] != result["data_sha256"]:
        raise ValueError(f"Data mismatch in {new}")
    with np.load(base/"predictions.npz") as a, np.load(new/"predictions.npz") as b:
        np.testing.assert_array_equal(a["y_true"], b["y_true"])
        before = a["y_pred"] == a["y_true"]
        after = b["y_pred"] == b["y_true"]
    gained = int((after & ~before).sum())
    lost = int((before & ~after).sum())
    return dict(condition=new.parent.name, frontend=new.name, n=len(after),
                baseline_pct=100*before.mean(), test_pct=100*after.mean(),
                delta_pp=100*(gained-lost)/len(after), corrected=gained, regressed=lost,
                mcnemar_exact_p=binomtest(gained,gained+lost).pvalue if gained+lost else 1.)


if __name__ == "__main__":
    rows = [compare(BASE/c/"dual_spectral_bands", ROOT/c/m)
            for c in CONDITIONS for m in ("fhscst","ncme") if (ROOT/c/m/"metrics.json").exists()]
    if rows:
        with (ROOT/"paired_accuracy.csv").open("w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(row)
