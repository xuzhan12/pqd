"""Validation-gated band routing and independent label-free replay."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import fhscst_band_split as split
from snr_benchmark import paired_fhscst_inference as api, nested_context as ctx

OUT = Path("experiments/fhscst_band_route26_20db")


def choose():
    with np.load(split.OUT/"val.npz") as d:
        result={}
        for a,b in split.PAIRS:
            mask=np.isin(d["baseline"],[a,b])
            result[str(a)]=max(("baseline","overlap","hard400"),
                               key=lambda k:int(sum(d[k][mask]==d["y_true"][mask])))
    return result


def predict(x, old, choices, cuts):
    pred=old.copy()
    for a,b in split.PAIRS:
        mode=choices[str(a)]
        idx=np.flatnonzero((old==a)|(old==b))
        if mode=="baseline" or not len(idx):
            continue
        w=torch.from_numpy(x[idx,:ctx.N])
        z=torch.cat([split.evidence(v.cuda(),a!=0) for v in w.split(18)]).cpu().numpy()
        pred[idx]=np.where(z[:,split.MODES.index(mode)]>cuts[f"{mode}_{a}"],b,a)
    return pred


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    choices=choose()
    cuts=json.loads((split.OUT/"metrics.json").read_text())["cuts"]
    ev,bases=ctx.frozen_short(),api.frozen.notch_harmonic.bank()
    # A second set of audit seeds is fixed here before this run.
    seeds=(9540621,9540622,9540623)
    report=dict(device=torch.cuda.get_device_name(),choices=choices,cuts=cuts,seeds=seeds,results={})
    for name in ("val","test",*seeds):
        x,y=split.trial.records(name)
        if isinstance(name,int):
            old=api.predict(x,ev,bases)
        else:
            with np.load(split.REF/f"{name}.npz") as d:
                np.testing.assert_array_equal(y,d["y_true"])
                old=d["paired_complex"]
        p=predict(x,old,choices,cuts)
        report["results"][str(name)]=dict(n=len(y),base=int(sum(old==y)),correct=int(sum(p==y)),
            gained=int(sum((p==y)&(old!=y))),lost=int(sum((p!=y)&(old==y))))
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,baseline=old,y_pred=p)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,report["results"][str(name)],flush=True)


if __name__=="__main__":
    main()
