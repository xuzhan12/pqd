"""Fit transient decision thresholds on an independent, balanced development sample."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import frozen_fractional as frozen, onset_bank
from snr_benchmark import fractional_onset as first
from data.generate_ieee1159_26 import FS,N,RECIPES,waveform
from snr_benchmark.data import add_noise,noisy_split,DEFAULT_DATA_DIR

OUT=Path("experiments/transient_calibration26_20db")
DEV_SEED=5628901
AUDIT=(5628902,5628903,5628904)


def scores(x,a):
    fn=(lambda w:onset_bank.evidence(w,False)) if a==0 else (lambda w:first.evidence(w,a))
    return torch.cat([fn(v.cuda()) for v in torch.from_numpy(x).split(24)]).cpu().numpy()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rng,noise=[np.random.default_rng(s) for s in np.random.SeedSequence(DEV_SEED).spawn(2)]
    t=np.arange(N)/FS
    report=dict(device=torch.cuda.get_device_name(),dev_seed=DEV_SEED,audit=AUDIT,dev={},results={})
    cuts={}
    for a,b in first.bands.PAIRS:
        y=rng.permutation(np.repeat([a,b],1600))
        x=add_noise(np.stack([waveform(RECIPES[k],rng,t) for k in y]),20,noise)
        ll=scores(x,a)
        standard=0. if a==0 else -.5
        options=list(dict.fromkeys([standard,0.,-.25,.25,-.5,.5,-.75,.75]))
        hits=[int(sum(np.where(ll>c,b,a)==y)) for c in options]
        cuts[a]=options[int(np.argmax(hits))]
        report["dev"][a]=dict(n=len(y),standard=standard,correct=hits[0],cut=cuts[a],calibrated=max(hits))
    previous=json.loads((first.OUT/"metrics.json").read_text())["cuts"]
    notch_cut=json.loads((frozen.notch.OUT/"metrics.json").read_text())["cut"]
    ev,bases=first.ctx.frozen_short(),frozen.notch.notch_harmonic.bank()
    for name in ("val","test",*AUDIT):
        if isinstance(name,int):
            full,y=first.bands.trial.records(name)
            _,old=frozen.predict(full,ev,bases,previous,notch_cut)
            x=full[:,:N]
        else:
            x,y=noisy_split(DEFAULT_DATA_DIR,name,"20dB",42)
            with np.load(frozen.notch.OUT/f"{name}.npz") as d:
                np.testing.assert_array_equal(y,d["y_true"])
                old=d["y_pred"]
        pred=old.copy()
        for a,b in first.bands.PAIRS:
            idx=np.flatnonzero(np.isin(old,[a,b]))
            ll=scores(x[idx],a)
            pred[idx]=np.where(ll>cuts[a],b,a)
        row=dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),
                 gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        report["results"][str(name)]=row
        if name=="val":
            report["accepted"]=row["correct"]>row["prior"]
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,y_pred=pred,prior=old)
        print(name,row,flush=True)
        if not report["accepted"]:
            break


if __name__=="__main__":
    main()
