"""Transient likelihood with coupled sub-sample onset and edge posteriors."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import fhscst_band_split as bands, nested_context as ctx
from snr_benchmark import paired_fhscst_inference as api

OUT=Path("experiments/fractional_onset26_20db")
SEEDS=(8103701,8103702,8103703)


def background(x,group,var):
    t=torch.arange(ctx.N,device=x.device)
    phase=2*math.pi*50*t/ctx.FS
    basis=torch.stack([f(m*phase) for m in ((1,3,5) if group==18 else (1,))
                       for f in (torch.cos,torch.sin)])
    if group==0:
        c=x@basis.T
        ref=(c/c.norm(dim=1,keepdim=True))@basis
        start=torch.arange(160,480,device=x.device)
        dur=torch.arange(256,640,device=x.device)
        # start/end sample indices are ceil of continuous event times.
        edge=2*(start[:,None]+1)+dur
        prob=torch.bincount(edge.flatten(),minlength=1604).float()
        return x-ref,(prob/prob.sum()).expand(len(x),-1)
    outside=(t<160)|(t>=1121)
    coef=torch.linalg.lstsq(basis[:,outside].T,x[:,outside].T).solution.T.contiguous()
    start=torch.arange(160,482,device=x.device)
    dur=torch.arange(256,641,device=x.device)
    end=start[:,None]+dur
    batch=torch.arange(len(x),device=x.device)
    def integral(z):
        cum=F.pad(z.cumsum(1),(1,0))
        return cum[:,end]-cum[:,start,None]
    ref=coef@basis
    for iteration in range(3):
        den=integral(ref.square()).clamp_min(.01)
        dot=integral((x-ref)*ref)
        level=(dot/den).clamp(-.85,-.15)
        logp=(dot*level-.5*den*level.square())/var[:,None,None]-.5*den.log()
        k=logp.flatten(1).argmax(1)
        i,j=k//len(dur),k%len(dur)
        inside=(t>=start[i,None])&(t<end[i,j][:,None])
        gain=1+level[batch,i,j,None]*inside
        if iteration<2:
            design=gain[:,None]*basis
            coef=torch.linalg.solve(design@design.transpose(1,2),design@x[:,:,None]).squeeze(2)
            ref=coef@basis
            if group==18:
                # Estimate coherent AM under the null before transient scoring.
                freq=torch.linspace(5,20,61,device=x.device)
                ang=2*math.pi*freq[:,None]*t/ctx.FS
                c,s=ang.cos(),ang.sin()
                base=gain*ref
                w=base.square()
                yc,ys=((x-base)*base)@c.T,((x-base)*base)@s.T
                cc,ss,cs=w@c.square().T,w@s.square().T,w@(c*s).T
                det=(cc*ss-cs.square()).clamp_min(.01)
                a,b=(ss*yc-cs*ys)/det,(cc*ys-cs*yc)/det
                f=(a*yc+b*ys).argmax(1)
                ref=ref*(1+a[batch,f,None]*c[f]+b[batch,f,None]*s[f])
    edge=(2*start[:,None]+dur).flatten()
    prob=torch.zeros(len(x),1604,device=x.device)
    prob.scatter_add_(1,edge.expand(len(x),-1),logp.flatten(1).softmax(1))
    return x-gain*ref,prob


def evidence(x,group):
    var=x.square().mean(1)/101
    residual,prob=background(x,group,var)
    times=torch.arange(287,802,device=x.device)
    frac=(torch.arange(4,device=x.device)+.5)/4
    # If the two fractional edge offsets are uniform, their average is
    # triangular. Offset at a half-integer midpoint wraps into the next sample.
    def triangle(v):
        return (1-(2*v-1).abs()).clamp_min(0)
    prior=(prob[:,2*times,None]*triangle(frac)+
           prob[:,2*times-1,None]*triangle(frac-.5)+
           prob[:,2*times+1,None]*triangle(frac+.5))
    prior=(prior/prior.sum((1,2),keepdim=True)).clamp_min(1e-35).log()
    rates=torch.linspace(500,1200,29,device=x.device)
    u=torch.arange(128,device=x.device)
    terms=[]
    for tau in (.0011875,.0015625,.0019375,.0023125,.0026875,.0030625,.0034375,.0038125):
        for j,off in enumerate(frac):
            ts=(u+off)/ctx.FS
            h=(ts<5*tau)*(-ts/tau).exp()*torch.sin(2*math.pi*rates[:,None]*ts)
            dot=F.conv1d(residual[:,None,287:929],h[:,None])
            norm=h.square().sum(1)
            for amp in (.1729,.2188,.2646,.3104,.3563,.4021,.4479,.4938,.5396,.5854,.6313,.6771):
                ll=(amp*dot-.5*amp**2*norm[None,:,None])/var[:,None,None]+prior[:,None,:,j]
                terms.append(ll.flatten(1).logsumexp(1))
    return torch.stack(terms).logsumexp(0)-math.log(len(terms)*len(rates)/len(frac))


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
                np.testing.assert_array_equal(y,d["y_true"])
                old=d["paired_complex"]
        pred=old.copy()
        for a,b in bands.PAIRS:
            idx=np.flatnonzero(np.isin(old,[a,b]))
            ll=torch.cat([evidence(v.cuda(),a) for v in torch.from_numpy(x[idx,:ctx.N]).split(24)]).cpu().numpy()
            assert np.isfinite(ll).all()
            if name=="val":
                cut=max((0.,-.5,.5),key=lambda c:sum(np.where(ll>c,b,a)==y[idx]))
                report["cuts"][a]=cut if sum(np.where(ll>cut,b,a)==y[idx])>=sum(old[idx]==y[idx]) else None
            if report["cuts"][a] is not None:
                pred[idx]=np.where(ll>report["cuts"][a],b,a)
        row=dict(n=len(y),base=int(sum(old==y)),correct=int(sum(pred==y)),
                 gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        report["results"][str(name)]=row
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,y_pred=pred,baseline=old)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,row,flush=True)


if __name__=="__main__":
    main()
