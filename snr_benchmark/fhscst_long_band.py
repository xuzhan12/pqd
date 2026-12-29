"""Paired LF/HF decomposition directly before the long-window FHSCST rows."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import paired_fhscst as trial, nested_context as ctx

OUT=Path("experiments/fhscst_long_band26_20db")
REF=Path("experiments/paired_fhscst_controls26_20db")


def split_scores(w,soft):
    hz=torch.fft.rfftfreq(w.shape[1],1/ctx.FS,device=w.device)
    lo=((150-hz)/40).clamp(0,1) if soft else (hz<130).float()
    spectrum=torch.fft.rfft(w)
    low=torch.fft.irfft(spectrum*lo,n=w.shape[1])
    high=w-low
    # Keep noise calibration common to the reference. row_scores estimates
    # variance from input power; compensate for the removed band's power.
    denom=w.double().square().mean(1)
    am=trial.row_scores(low)[:,2,0]*low.double().square().mean(1)/denom
    tone=trial.row_scores(high)[:,2,1]*high.double().square().mean(1)/denom
    return torch.stack((am,tone),1)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads((trial.OUT/"metrics.json").read_text())
    cuts=spec["cuts"][spec["selected"]]
    report={"cutoff_hz":130,"transition_hz":[110,150],"results":{}}
    for name in ("val","test",*trial.BLIND):
        x,y=trial.records(name)
        with np.load(REF/f"{name}.npz") as data:
            np.testing.assert_array_equal(data["y_true"],y)
            base,old=data["paired_complex"],data["original_0.8"]
        ix=np.flatnonzero(np.isin(old,np.array(trial.AM_PAIRS+trial.TONE_PAIRS).flatten()))
        w=torch.from_numpy(x[ix,ctx.N:])
        row={"n":len(y),"baseline":int(sum(base==y))}
        for soft in (False,True):
            features=np.zeros((len(y),2))
            features[ix]=torch.cat([split_scores(v.cuda(),soft) for v in w.split(48)]).cpu().numpy()
            pred,_=trial.classify(old,None,features,cuts)
            row["overlap" if soft else "hard"]=dict(correct=int(sum(pred==y)),
                changed=int(sum(pred!=base)),gained=int(sum((pred==y)&(base!=y))),
                lost=int(sum((pred!=y)&(base==y))))
        report["results"][str(name)]=row
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,row,flush=True)


if __name__=="__main__":
    main()
