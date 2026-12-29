"""Recheck low-margin paired FHSCST decisions by direct coherent evidence."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import residual_dev as dev, frozen_fractional as model
from snr_benchmark import paired_fhscst_controls as ctrl

OUT=Path("experiments/fhscst_margin26_20db")
SEEDS=(6839211,6839212,6839213)


def candidates(x,old,cuts):
    options={m:old.copy() for m in (3,6,12)}
    for axis,pairs in enumerate((ctrl.trial.AM_PAIRS,ctrl.trial.TONE_PAIRS)):
        for a,b in pairs:
            ix=np.flatnonzero(np.isin(old,[a,b]))
            if not len(ix):
                continue
            vals=[]
            for w in torch.from_numpy(x[ix,ctrl.ctx.N:]).split(48):
                w=w.cuda()
                q=ctrl.trial.row_scores(w)[:,2,axis]
                ll=ctrl.ctx.tone_evidence(w) if axis else ctrl.am.score(w,False)
                vals.append(torch.stack((q,ll),1).cpu().numpy())
            q,ll=np.concatenate(vals).T
            cut=cuts[f"{a}_{b}"]
            for m,p in options.items():
                # Only intervene when the direct likelihood contradicts the initial
                # label in a pair near its FHSCST threshold. Two passes may share an
                # unmodulated class; keep any earlier positive AM correction.
                mask=(abs(q-cut)<=m)&(p[ix]==old[ix])
                p[ix[mask]]=np.where(ll[mask]>0,b,a)
    return options


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads((ctrl.trial.OUT/"metrics.json").read_text())
    cuts=spec["cuts"][spec["selected"]]
    fc=json.loads((model.first.OUT/"metrics.json").read_text())["cuts"]
    nc=json.loads((model.notch.OUT/"metrics.json").read_text())["cut"]
    ev,bases=ctrl.ctx.frozen_short(),model.notch.notch_harmonic.bank()
    report=dict(seeds=SEEDS,results={})
    for name in (dev.SEED,"val","test",*SEEDS):
        x,y=ctrl.trial.records(name)
        if name in SEEDS:
            _,old=model.predict(x,ev,bases,fc,nc)
        else:
            path=dev.OUT/"dev.npz" if name==dev.SEED else model.notch.OUT/f"{name}.npz"
            with np.load(path) as d:
                np.testing.assert_array_equal(y,d["y_true"])
                old=d["y_pred"]
        options=candidates(x,old,cuts)
        if name==dev.SEED:
            margin=max(options,key=lambda m:sum(options[m]==y))
            report["margin"]=margin
        pred=options[report["margin"]]
        gains=int(sum((old!=y)&(pred==y)))
        losses=int(sum((old==y)&(pred!=y)))
        row=dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),gained=gains,lost=losses)
        report["results"][str(name)]=row
        reject=(name==dev.SEED and gains<=losses) or (name=="val" and gains<losses)
        if reject:
            report["rejected_on"]=str(name)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,y_pred=pred,prior=old)
        print(name,row,flush=True)
        if reject:
            break


if __name__=="__main__":
    main()
