"""Full-band and shrinkage-whitened transient likelihood on matched 20 dB records."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import fhscst_band_split as bands, midpoint, nested_context as ctx
from snr_benchmark import paired_fhscst_inference as api
from snr_benchmark.joint_harmonic import components

OUT = Path("experiments/fhscst_band_noise26_20db")
SEEDS = (9631701,9631702,9631703)


def scores(x,sag):
    n=x.shape[1]
    var=x.square().mean(1)/101
    if sag:
        _,r,_,_=components(x,return_residual=True)
        prior=midpoint.event_log_prior(x,var)
    else:
        r=x
        t=torch.arange(287,802,device=x.device)
        prior=torch.minimum(t-286,802-t).clamp(1,192).float().log()[None]
        prior=prior-prior.logsumexp(1,keepdim=True)
    freq=torch.fft.rfftfreq(n,1/ctx.FS,device=x.device)
    z=torch.fft.rfft(r)
    if not sag:
        z[:,10]=0
    # Median spectral power estimates from LF and HF, with shrinkage towards
    # the benchmark noise scale to stabilize the fewer LF bins.
    power=z.abs().square()/(n*math.log(2))
    def precision(mask):
        ratio=power[:,mask].median(1).values/var
        return (0.5+0.5*ratio).clamp(.5,2).reciprocal()
    low=precision((freq>=80)&(freq<400))
    high=precision((freq>=400)&(freq<=3000))
    transition=((freq-300)/200).clamp(0,1)
    weight=(1-transition)*low[:,None]+transition*high[:,None]
    # Same templates and timing prior in both arms.
    weights=torch.stack((torch.ones_like(weight),weight))
    traces=torch.fft.irfft(weights*z[None],n=n)
    u=torch.arange(128,device=x.device)
    centers=torch.arange(500,1201,25,device=x.device)
    sums=[]
    for tau in (.001375,.002125,.002875,.003625):
        for off in (.25,.75):
            t=(u+off)/ctx.FS
            kernel=(t<5*tau)*(-t/tau).exp()*torch.sin(2*math.pi*centers[:,None]*t)
            energy=torch.fft.rfft(kernel,n=n).abs().square()
            energy[:,1:-1]*=2
            norm=weights@energy.T/n
            dot=F.conv1d(traces.reshape(-1,1,n)[:,:,287:929],kernel[:,None]).reshape(2,len(x),len(centers),-1)
            for amp in (.18,.25,.32,.39,.46,.53,.60,.67):
                ll=(amp*dot-.5*amp**2*norm[:,:,:,None])/var[None,:,None,None]+prior[None,:,None]
                sums.append(ll.flatten(2).logsumexp(2))
    return (torch.stack(sums).logsumexp(0)-math.log(len(sums)*len(centers))).T,low/high


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(device=torch.cuda.get_device_name(),seeds=SEEDS,cuts={},results={})
    ev,bases=ctx.frozen_short(),api.frozen.notch_harmonic.bank()
    for name in ("val","test",*SEEDS):
        x,y=bands.trial.records(name)
        if isinstance(name,int):
            old=api.predict(x,ev,bases)
        else:
            with np.load(bands.REF/f"{name}.npz") as d:
                np.testing.assert_array_equal(d["y_true"],y)
                old=d["paired_complex"]
        pred=[old.copy(),old.copy()]
        ratios=[]
        for a,b in bands.PAIRS:
            idx=np.flatnonzero(np.isin(old,[a,b]))
            out=[scores(batch.cuda(),a!=0) for batch in torch.from_numpy(x[idx,:ctx.N]).split(18)]
            ll=torch.cat([s for s,_ in out]).cpu().numpy()
            ratios.extend(torch.cat([v for _,v in out]).cpu().tolist())
            assert np.isfinite(ll).all()
            for j,mode in enumerate(("equal","adaptive")):
                key=f"{mode}_{a}"
                if name=="val":
                    report["cuts"][key]=max((0.,-.5,.5),key=lambda c:sum(np.where(ll[:,j]>c,b,a)==y[idx]))
                pred[j][idx]=np.where(ll[:,j]>report["cuts"][key],b,a)
        row=dict(n=len(y),baseline=int(sum(old==y)),weight_ratio_quantiles=np.quantile(ratios,[.1,.5,.9]).tolist())
        for mode,p in zip(("equal","adaptive"),pred):
            row[mode]=dict(correct=int(sum(p==y)),gained=int(sum((p==y)&(old!=y))),
                           lost=int(sum((p!=y)&(old==y))))
        row["adaptive_vs_equal"]=dict(gained=int(sum((pred[1]==y)&(pred[0]!=y))),lost=int(sum((pred[1]!=y)&(pred[0]==y))))
        report["results"][str(name)]=row
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,baseline=old,equal=pred[0],adaptive=pred[1])
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,row,flush=True)


if __name__=="__main__":
    main()
