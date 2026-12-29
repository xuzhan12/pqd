"""Paired short-window band-split ablation on the frozen long-window FHSCST system."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import midpoint, paired_fhscst as trial, paired_fhscst_inference as api
from snr_benchmark import nested_context as ctx
from snr_benchmark.joint_harmonic import components

OUT = Path("experiments/fhscst_band_split26_20db")
REF = Path("experiments/paired_fhscst_controls26_20db")
PAIRS = [(0,6),(1,13),(18,23)]
BLIND = (8420511,8420512,8420513)
MODES = ("hard400","overlap")


def evidence(x, sag):
    n=x.shape[1]
    hz=torch.fft.rfftfreq(n,1/ctx.FS,device=x.device)
    var=x.square().mean(1)/101
    if sag:
        _,resid,_,_=components(x,return_residual=True)
        prior=midpoint.event_log_prior(x,var)
    else:
        resid=x
        mid=torch.arange(287,802,device=x.device)
        # Sum of a uniform start time and half a uniform duration.
        prior=torch.minimum(mid-286,802-mid).clamp(1,192).float().log()[None]
        prior=prior-prior.logsumexp(1,keepdim=True)
    hard=(hz>=400).float()
    high=((hz-300)/200).clamp(0,1)
    # Hard split uses HF evidence only; tapered split also retains a quarter
    # of the LF residual for the short, non-bandlimited oscillatory pulse.
    weights=torch.stack((hard,high))
    gains=torch.tensor([0.,.25],device=x.device)[:,None]
    weights=weights+(1-weights)*gains
    # Project the observed short trace into complementary LF/HF components.
    # For sag cases use the estimated residual in LF and the raw trace in HF
    # in the refinement; the hard split uses the residual, like the baseline.
    spectrum=torch.fft.rfft(resid)
    signals=torch.fft.irfft(weights[:,None]*spectrum[None],n=n)
    # Remove the nuisance fundamental from the softly weighted normal case.
    if not sag:
        spectrum=spectrum.clone()
        spectrum[:,10]=0
        signals=torch.fft.irfft(weights[:,None]*spectrum[None],n=n)
    elif sag:
        signals[1]=torch.fft.irfft(high*torch.fft.rfft(x)+(1-high)*.25*spectrum,n=n)
    u=torch.arange(128,device=x.device)
    freqs=torch.arange(500,1201,25,device=x.device)
    pieces=[]
    for tau in (.001375,.002125,.002875,.003625):
        for off in (.25,.75):
            t=(u+off)/ctx.FS
            kernel=(t<5*tau)*(-t/tau).exp()*torch.sin(2*math.pi*freqs[:,None]*t)
            # Matched-filter norm under the same spectral projection.
            power=torch.fft.rfft(kernel,n=n).abs().square()
            power[:,1:-1]*=2
            norm=weights@power.T/n
            dot=F.conv1d(signals.reshape(-1,1,n)[:,:,287:929],kernel[:,None]).reshape(2,len(x),len(freqs),-1)
            for amp in (.18,.25,.32,.39,.46,.53,.60,.67):
                ll=(amp*dot-.5*amp**2*norm[:,None,:,None])/var[None,:,None,None]+prior[None,:,None]
                pieces.append(ll.flatten(2).logsumexp(2))
    return (torch.stack(pieces).logsumexp(0)-math.log(len(pieces)*len(freqs))).T


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    report=dict(device=torch.cuda.get_device_name(),blind_seeds=BLIND,cuts={},results={})
    ev,bases=ctx.frozen_short(),api.frozen.notch_harmonic.bank()
    for split in ("val","test",*BLIND):
        x,y=trial.records(split)
        if split in ("val","test"):
            with np.load(REF/f"{split}.npz") as data:
                np.testing.assert_array_equal(y,data["y_true"])
                old=data["paired_complex"]
        else:
            old=api.predict(x,ev,bases)
        preds=[old.copy(),old.copy()]
        for a,b in PAIRS:
            ix=np.flatnonzero((old==a)|(old==b))
            w=torch.from_numpy(x[ix,:ctx.N])
            scores=torch.cat([evidence(batch.cuda(),a!=0) for batch in w.split(18)]).cpu().numpy()
            assert np.isfinite(scores).all()
            for j,mode in enumerate(MODES):
                key=f"{mode}_{a}"
                if split=="val":
                    report["cuts"][key]=max((0.,-.5,.5),key=lambda cut:sum(np.where(scores[:,j]>cut,b,a)==y[ix]))
                preds[j][ix]=np.where(scores[:,j]>report["cuts"][key],b,a)
        row={"baseline":int(sum(old==y)),"n":len(y)}
        for mode,p in zip(MODES,preds):
            row[mode]=dict(correct=int(sum(p==y)),gained=int(sum((p==y)&(old!=y))),
                           lost=int(sum((p!=y)&(old==y))),
                           pairs={str(a):int(sum((p==y)&np.isin(old,[a,b]))-sum((old==y)&np.isin(old,[a,b]))) for a,b in PAIRS})
        report["results"][str(split)]=row
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,baseline=old,hard400=preds[0],overlap=preds[1])
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(split,row,flush=True)


if __name__=="__main__":
    run()
