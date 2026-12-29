"""Conditional transient scoring with a steady background estimated outside the event."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import fractional_onset as first

ctx=first.ctx
OUT=Path("experiments/conditional_transient26_20db")
SEEDS=(8103731,8103732,8103733)


def template(w,group):
    t=torch.arange(w.shape[1],device=w.device)/ctx.FS
    tail=slice(ctx.N,None)
    phase=2*math.pi*50*t
    H=torch.stack([fn(k*phase) for k in ((1,3,5) if group==18 else (1,))
                   for fn in (torch.cos,torch.sin)])
    coef=2*w[:,tail]@H[:,tail].T/(w.shape[1]-ctx.N)
    coef[:,:2]/=coef[:,:2].norm(dim=1,keepdim=True)
    base=coef@H
    if group!=18:
        return base[:,:ctx.N]
    rates=torch.arange(5.,20.001,.0625,device=w.device)
    theta=2*math.pi*rates[:,None]*t
    co,si=theta.cos(),theta.sin()
    c,s=co[:,tail],si[:,tail]
    weight=base[:,tail].square()
    obs=(w[:,tail]-base[:,tail])*base[:,tail]
    yc,ys=obs@c.T,obs@s.T
    cc,ss,cs=weight@c.square().T,weight@s.square().T,weight@(c*s).T
    det=(cc*ss-cs.square()).clamp_min(.01)
    a,b=(ss*yc-cs*ys)/det,(cc*ys-cs*yc)/det
    k=(a*yc+b*ys).argmax(1)
    row=torch.arange(len(w),device=w.device)
    return base[:,:ctx.N]*(1+a[row,k,None]*co[k,:ctx.N]+b[row,k,None]*si[k,:ctx.N])


def score(w,group):
    x=w[:,:ctx.N]
    ref=template(w,group)
    n=ctx.N
    ti=torch.arange(n,device=x.device)
    if group:
        starts=torch.arange(160,482,device=x.device)
        ends=starts[:,None]+torch.arange(256,641,device=x.device)
        def integ(v):
            cum=F.pad(v.cumsum(1),(1,0))
            return cum[:,ends]-cum[:,starts,None]
        den=integ(ref.square()).clamp_min(.01)
        dot=integ(ref*(x-ref))
        level=(dot/den).clamp(-.85,-.15)
        logp=(dot*level-.5*den*level.square())/(x.square().mean(1)[:,None,None]/101)-.5*den.log()
        k=logp.flatten(1).argmax(1)
        i,j=k//ends.shape[1],k%ends.shape[1]
        gate=(ti>=starts[i,None])&(ti<ends[i,j][:,None])
        ref=ref*(1+level[torch.arange(len(w),device=x.device),i,j,None]*gate)
        p=torch.zeros(len(w),1604,device=x.device)
        p.scatter_add_(1,(starts[:,None]+ends).flatten().expand(len(w),-1),logp.flatten(1).softmax(1))
    else:
        edge=2*(torch.arange(160,480,device=x.device)[:,None]+1)+torch.arange(256,640,device=x.device)
        p=torch.bincount(edge.flatten(),minlength=1604).float()
        p=(p/p.sum()).expand(len(w),-1)
    times=torch.arange(287,802,device=x.device)
    frac=(torch.arange(4,device=x.device)+.5)/4
    def tri(v):
        return (1-(2*v-1).abs()).clamp_min(0)
    pm=p[:,2*times,None]*tri(frac)+p[:,2*times-1,None]*tri(frac-.5)+p[:,2*times+1,None]*tri(frac+.5)
    pm=(pm/pm.sum((1,2),keepdim=True)).clamp_min(1e-35).log()
    var=ref.square().mean(1)[:,None,None]/100
    r=x-ref
    rss=r.square().sum(1)[:,None,None]
    rates=torch.linspace(500,1200,29,device=x.device)
    u=torch.arange(128,device=x.device)
    acc=[]
    for tau in (.00125,.00175,.00225,.00275,.00325,.00375):
        for j,off in enumerate(frac):
            ts=(u+off)/ctx.FS
            h=(ts<5*tau)*(-ts/tau).exp()*torch.sin(2*math.pi*rates[:,None]*ts)
            proj=F.conv1d(r[:,None,287:929],h[:,None])
            carrier=F.conv1d(ref[:,None,287:929],h[:,None])
            norm=h.square().sum(1)[None,:,None]
            for amp in (.1729,.2188,.2646,.3104,.3563,.4021,.4479,.4938,.5396,.5854,.6313,.6771):
                energy=amp**2*norm
                dv=(2*amp*carrier+energy)/(n*100)
                var1=var+dv
                ll=.5*(rss*dv/(var*var1)-n*torch.log1p(dv/var))+(amp*proj-.5*energy)/var1
                acc.append((ll+pm[:,None,:,j]).flatten(1).logsumexp(1))
    return torch.stack(acc).logsumexp(0)-math.log(len(acc)*len(rates)/len(frac))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(seeds=SEEDS,device=torch.cuda.get_device_name(),cuts={},results={})
    previous=json.loads((first.OUT/"metrics.json").read_text())["cuts"]
    ev,bases=ctx.frozen_short(),first.api.frozen.notch_harmonic.bank()
    for name in ("val","test",*SEEDS):
        x,y=first.bands.trial.records(name)
        if isinstance(name,int):
            raw=first.api.predict(x,ev,bases)
            old=raw.copy()
            for a,b in first.bands.PAIRS:
                cut=previous[str(a)]
                if cut is not None:
                    ix=np.flatnonzero(np.isin(raw,[a,b]))
                    ll=torch.cat([first.evidence(v.cuda(),a) for v in torch.from_numpy(x[ix,:ctx.N]).split(24)]).cpu().numpy()
                    old[ix]=np.where(ll>cut,b,a)
        else:
            with np.load(first.OUT/f"{name}.npz") as d:
                np.testing.assert_array_equal(y,d["y_true"])
                old=d["y_pred"]
        pred=old.copy()
        for a,b in first.bands.PAIRS:
            ix=np.flatnonzero(np.isin(old,[a,b]))
            ll=torch.cat([score(v.cuda(),a) for v in torch.from_numpy(x[ix]).split(20)]).cpu().numpy()
            assert np.isfinite(ll).all()
            if name=="val":
                cut=max((0.,-.25,.25,-.5,.5),key=lambda c:sum(np.where(ll>c,b,a)==y[ix]))
                report["cuts"][a]=cut if sum(np.where(ll>cut,b,a)==y[ix])>sum(old[ix]==y[ix]) else None
            if report["cuts"][a] is not None:
                pred[ix]=np.where(ll>report["cuts"][a],b,a)
        row=dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),gained=int(sum((pred==y)&(old!=y))),
                 lost=int(sum((pred!=y)&(old==y))))
        report["results"][str(name)]=row
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,y_pred=pred,prior=old)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(name,row,flush=True)
        if name=="val" and all(c is None for c in report["cuts"].values()):
            print("No validation improvement; candidate rejected before test.",flush=True)
            break


if __name__=="__main__":
    main()
