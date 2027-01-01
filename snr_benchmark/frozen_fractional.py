"""Frozen replay from raw input; thresholds come from validation only."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import fractional_onset as first, steady_notch as notch

OUT=Path("experiments/frozen_fractional26_20db")
SEEDS=(9448701,9448702,9448703)


def predict(x,evaluate,bases,cuts,notch_cut):
    old=first.api.predict(x,evaluate,bases)
    return old, finish(x,old,bases,cuts,notch_cut)


def finish(x,old,bases,cuts,notch_cut):
    pred=old.copy()
    for a,b in first.bands.PAIRS:
        idx=np.flatnonzero(np.isin(old,[a,b]))
        if cuts[str(a)] is None or not len(idx):
            continue
        ll=torch.cat([first.evidence(v.cuda(),a) for v in torch.from_numpy(x[idx,:first.ctx.N]).split(24)]).cpu().numpy()
        pred[idx]=np.where(ll>cuts[str(a)],b,a)
    idx=np.flatnonzero(np.isin(old,[14,24]))
    if notch_cut is not None and len(idx):
        ll=notch.score(x[idx,first.ctx.N:12*first.ctx.N],bases)
        pred[idx]=np.where(ll>notch_cut,24,14)
    return pred


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cuts=json.loads((first.OUT/"metrics.json").read_text())["cuts"]
    cut=json.loads((notch.OUT/"metrics.json").read_text())["cut"]
    ev,bases=first.ctx.frozen_short(),notch.notch_harmonic.bank()
    report=dict(device=torch.cuda.get_device_name(),seeds=SEEDS,cuts=cuts,notch_cut=cut,results={})
    for name in ("test",*SEEDS):
        x,y=first.bands.trial.records(name)
        old,pred=predict(x,ev,bases,cuts,cut)
        if name=="test":
            with np.load(notch.OUT/"test.npz") as ref:
                np.testing.assert_array_equal(y,ref["y_true"])
                np.testing.assert_array_equal(pred,ref["y_pred"])
        row=dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),
                 gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        report["results"][str(name)]=row
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,y_pred=pred,baseline=old)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,row,flush=True)


if __name__=="__main__":
    main()
