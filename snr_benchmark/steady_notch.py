"""Persistent odd-harmonic test for swell/notching with and without harmonic tones."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import fractional_onset as first, notch_harmonic

OUT=Path("experiments/steady_notch26_20db")


def score(tail,bases):
    vals=[]
    for w in torch.from_numpy(tail).split(32):
        w=w.cuda().double()
        cycles=w.reshape(len(w),-1,64)
        signs=1-2*(torch.arange(cycles.shape[1],device=w.device)%2)
        fold=(cycles*signs[None,:,None]).mean(1)
        fits=[(fold@q).square().sum(2).amax(0) for q in bases]
        vals.append((fits[1]-fits[0])/(2*w.square().mean(1)/(101*cycles.shape[1])))
    return torch.cat(vals).cpu().numpy()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(audit_seeds=first.SEEDS,device=torch.cuda.get_device_name())
    bases=notch_harmonic.bank()
    for split in ("val","test",*first.SEEDS):
        x,y=first.bands.trial.records(split)
        with np.load(first.OUT/f"{split}.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old=data["y_pred"]
        idx=np.flatnonzero(np.isin(old,[14,24]))
        ll=score(x[idx,first.ctx.N:],bases)
        if split=="val":
            cut=max((16,20,24),key=lambda v:sum(np.where(ll>v,24,14)==y[idx]))
            report["cut"]=cut if sum(np.where(ll>cut,24,14)==y[idx])>sum(old[idx]==y[idx]) else None
        pred=old.copy()
        if report["cut"] is not None:
            pred[idx]=np.where(ll>report["cut"],24,14)
        report[str(split)]=dict(n=len(y),correct=int(sum(pred==y)),prior=int(sum(old==y)),
            gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
        print(split,report[str(split)],flush=True)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
