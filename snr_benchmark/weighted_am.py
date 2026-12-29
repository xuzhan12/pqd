"""Coherent 0.8 s AM demodulation with RMS step and noise-power compensation."""
import math
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import joint_context as joint, nested_context as ctx

OUT = Path("experiments/weighted_am26_20db")


def evidence(x, pulse):
    x = x.double()
    n = x.shape[1]
    time = torch.arange(n, device=x.device)
    phase = 2*math.pi*50*time.double()/ctx.FS
    basis = torch.stack([f(h*phase) for h in (1,3,5) for f in (torch.cos,torch.sin)])
    coef = 2*x[:,ctx.N:]@basis[:,ctx.N:].T/(n-ctx.N)
    coef[:,:2] /= coef[:,:2].norm(dim=1,keepdim=True)
    ref = coef@basis
    starts = torch.arange(160,481,2,device=x.device)
    ends = starts[:,None]+torch.arange(256,641,2,device=x.device)
    def integral(v):
        p = F.pad(v[:,:ctx.N].cumsum(1),(1,0))
        return p[:,ends]-p[:,starts,None]
    den = integral(ref.square()).clamp_min(.01)
    dot = integral((x-ref)*ref)
    best = (dot.square()/den).flatten(1).argmax(1)
    i,j = best//ends.shape[1],best%ends.shape[1]
    lo,hi = starts[i,None],ends[i,j][:,None]
    inside = (time>=lo)&(time<hi)
    gain = 1+(dot/den)[torch.arange(len(x),device=x.device),i,j,None]*inside
    template = gain*ref
    keep = ((time-lo).abs()>6)&((time-hi).abs()>6)
    if pulse:
        mid = (lo+hi)/2
        keep &= (time<mid-14)|(time>mid+45)
    var = x.reshape(len(x),-1,ctx.N).square().mean(2).repeat_interleave(ctx.N,dim=1)/101
    invsd = keep/var.sqrt()
    resid = (x-template)*invsd
    signal = template*invsd
    # Project out the unknown event level, carrier phase and harmonic coefficients.
    tangent = coef[:,1,None]*basis[0]-coef[:,0,None]*basis[1]
    u = torch.cat(((inside*ref)[:,None], (gain*tangent)[:,None],gain[:,None]*basis[None,2:]),1)*invsd[:,None]
    u = torch.linalg.solve_triangular(torch.linalg.cholesky(u@u.transpose(1,2)),u,upper=False)
    resid -= ((u@resid[:,:,None]).transpose(1,2)@u).squeeze(1)
    freq = torch.linspace(5,20,121,device=x.device,dtype=x.dtype)
    angle = 2*math.pi*freq[:,None]*time/ctx.FS
    c,s = angle.cos(),angle.sin()
    yc,ys = (resid*signal)@c.T,(resid*signal)@s.T
    pc,ps = (u*signal[:,None])@c.T,(u*signal[:,None])@s.T
    w = signal.square()
    cc,ss,cs = w@c.square().T-pc.square().sum(1),w@s.square().T-ps.square().sum(1),w@(c*s).T-(pc*ps).sum(1)
    ph = torch.arange(32,device=x.device,dtype=x.dtype)*2*math.pi/32
    cp,sp = ph.cos(),ph.sin()
    proj = yc[:,:,None]*cp+ys[:,:,None]*sp
    gram = cc[:,:,None]*cp.square()+ss[:,:,None]*sp.square()+2*cs[:,:,None]*cp*sp
    amp = .01+(torch.arange(24,device=x.device,dtype=x.dtype)+.5)*.05/24
    ll = proj[:,:,:,None]*amp-.5*gram[:,:,:,None]*amp.square()
    return ll.flatten(1).logsumexp(1)-math.log(121*32*24)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report = dict(device=torch.cuda.get_device_name(), fresh_seed=20270103,cuts={})
    ctx.AUDIT_SEED = report["fresh_seed"]
    for split in ("val","test","fresh"):
        x,y = ctx.records(split)
        with np.load(joint.OUT/f"{split}.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old = data["y_pred"]
        pred = old.copy()
        for a,b in [(2,11),(10,18),(12,20)]:
            idx = np.flatnonzero((old==a)|(old==b))
            ll = torch.cat([evidence(v.cuda(),a==12) for v in torch.from_numpy(x[idx]).split(32)]).cpu().numpy()
            if split=="val":
                cut = max((0.,-.5,.5),key=lambda k:sum(np.where(ll>k,b,a)==y[idx]))
                report["cuts"][a] = cut if sum(np.where(ll>cut,b,a)==y[idx])>=sum(old[idx]==y[idx]) else None
            cut = report["cuts"][a]
            if cut is not None:
                pred[idx] = np.where(ll>cut,b,a)
        report[split] = dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),
            gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
