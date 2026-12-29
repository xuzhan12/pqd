"""Short-window decaying sinusoid evidence for two ambiguous label pairs."""
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from snr_benchmark import step_am as step
from snr_benchmark.joint_harmonic import components
from snr_benchmark.data import noisy_split, DEFAULT_DATA_DIR

OUT=Path("experiments/onset_bank26_20db")


def evidence(w,sag):
    t=torch.arange(128,device=w.device)
    var=w.square().mean(1)/101
    if sag:
        _,r,mid,_=components(w,return_residual=True)
    else:
        theta=torch.arange(w.shape[1],device=w.device)*(2*math.pi*50/6400)
        h=torch.stack([theta.cos(),theta.sin()])
        r=w-(2/w.shape[1])*(w@h.T)@h
    # Sum likelihoods over discretized start, frequency, decay, amplitude and fractional onset.
    hz=torch.arange(500,1201,50,device=w.device)
    times=torch.arange(287,802,device=w.device)
    if sag:
        prior=-(times-mid[:,None]).abs()/4
    else:
        prior=(torch.minimum(times-286,802-times).float().clamp(1,192)).log().expand(len(w),-1)
    prior=prior-prior.logsumexp(1,keepdim=True)
    chunks=[]
    for tau in (.001375,.002125,.002875,.003625):
        for offset in (.25,.75):
            u=(t+offset)/6400
            h=(u<5*tau)*(-u/tau).exp()*torch.sin(2*math.pi*hz[:,None]*u)
            dot=F.conv1d(r[:,None,287:802+127],h[:,None])
            norm=h.square().sum(1)
            for amp in (.18,.25,.32,.39,.46,.53,.60,.67):
                ll=(amp*dot-.5*amp**2*norm[None,:,None])/var[:,None,None]+prior[:,None]
                chunks.append(ll.flatten(1).logsumexp(1))
    return torch.stack(chunks).logsumexp(0)-math.log(len(chunks)*len(hz))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    thresholds={}
    result=dict(thresholds=thresholds,audit_seed=20270103)
    for split in ("val","test","fresh"):
        saved=np.load(step.OUT/f"{split}.npz")
        if split=="fresh":
            step.context.AUDIT_SEED=result["audit_seed"]
            x,y=step.context.records(split)
            x=x[:,:1280]
        else:
            x,y=noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
        np.testing.assert_array_equal(y,saved["y_true"])
        old=saved["y_pred"]
        pred=old.copy()
        for a,b in [(0,6),(1,13)]:
            ix=np.flatnonzero((old==a)|(old==b))
            ll=torch.cat([evidence(batch.cuda(),bool(a)) for batch in torch.from_numpy(x[ix]).split(32)]).cpu().numpy()
            if split=="val":
                best=int((old[ix]==y[ix]).sum())
                thresholds[str(a)]=None
                for cut in (0.,-.5,.5,-1.,1.):
                    hits=int((np.where(ll>cut,b,a)==y[ix]).sum())
                    if hits>best:
                        best=hits
                        thresholds[str(a)]=cut
            cut=thresholds[str(a)]
            if cut is not None:
                pred[ix]=np.where(ll>cut,b,a)
        result[split]=dict(correct=int((pred==y).sum()),prior=int((old==y).sum()),n=len(y),
                           gained=int(((pred==y)&(old!=y)).sum()),lost=int(((pred!=y)&(old==y)).sum()))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
