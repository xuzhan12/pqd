"""Transient matching with a posterior over RMS-event midpoint, using only 0.2 s."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import notch_harmonic, nested_context as ctx
from snr_benchmark.joint_harmonic import components

OUT = Path("experiments/midpoint26_20db")


def event_log_prior(x,var):
    t = torch.arange(ctx.N,device=x.device)
    h = torch.stack([fn(2*math.pi*50*t/ctx.FS) for fn in (torch.cos,torch.sin)])
    c = x@h.T
    ref = (c/c.norm(dim=1,keepdim=True))@h
    # Refine the unstepped waveform using samples guaranteed outside the step.
    mask = (t<160)|(t>=1121)
    basis = torch.stack([fn(2*math.pi*m*50*t/ctx.FS) for m in (1,3,5) for fn in (torch.cos,torch.sin)])
    coef = torch.linalg.lstsq(basis[:,mask].T,x[:,mask].T).solution.T
    ref = coef@basis
    start = torch.arange(160,481,device=x.device)
    duration = torch.arange(256,641,device=x.device)
    end = start[:,None]+duration
    def integ(z):
        p = F.pad(z.cumsum(1),(1,0))
        return p[:,end]-p[:,start,None]
    den = integ(ref.square()).clamp_min(1)
    dot = integ((x-ref)*ref)
    gain = (dot/den).clamp(-.85,-.15)
    logp = (dot*gain-.5*den*gain.square())/var[:,None,None]-.5*den.log()
    prob = logp.flatten(1).softmax(1)
    midpoint = (start[:,None]+(duration+1)//2).flatten()-287
    prior = torch.zeros(len(x),515,device=x.device)
    prior.scatter_add_(1,midpoint.expand(len(x),-1),prob)
    prior = F.avg_pool1d(F.pad(prior[:,None],(2,2)),5,stride=1)[:,0]
    prior = (prior/prior.sum(1,keepdim=True)).clamp_min(1e-35).log()
    return prior


def evidence(x):
    _, resid, _, _ = components(x,return_residual=True)
    var = x.square().mean(1)/101
    prior = event_log_prior(x,var)
    u = torch.arange(128,device=x.device)
    hz = torch.arange(500,1201,25,device=x.device)
    scores = []
    for tau in (.001375,.002125,.002875,.003625):
        for off in (.25,.75):
            ts = (u+off)/ctx.FS
            kernel = (ts<5*tau)*(-ts/tau).exp()*torch.sin(2*math.pi*hz[:,None]*ts)
            dot = F.conv1d(resid[:,None,287:929],kernel[:,None])
            norm = kernel.square().sum(1)
            for amp in (.18,.25,.32,.39,.46,.53,.60,.67):
                ll = (amp*dot-.5*amp**2*norm[None,:,None])/var[:,None,None]+prior[:,None]
                scores.append(ll.flatten(1).logsumexp(1))
    return torch.stack(scores).logsumexp(0)-math.log(len(scores)*len(hz))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report = dict(device=torch.cuda.get_device_name(),fresh_seed=20270103,cuts={})
    ctx.AUDIT_SEED = report["fresh_seed"]
    for split in ("val","test","fresh"):
        x,y = ctx.records(split)
        with np.load(notch_harmonic.OUT/f"{split}.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old = data["y_pred"]
        pred = old.copy()
        for a,b in ((1,13),(18,23)):
            idx = np.flatnonzero((old==a)|(old==b))
            ll = torch.cat([evidence(v.cuda()) for v in torch.from_numpy(x[idx,:ctx.N]).split(20)]).cpu().numpy()
            if split=="val":
                cut=max((0.,-.5,.5),key=lambda k:sum(np.where(ll>k,b,a)==y[idx]))
                report["cuts"][a]=cut if sum(np.where(ll>cut,b,a)==y[idx])>=sum(old[idx]==y[idx]) else None
            cut=report["cuts"][a]
            if cut is not None:
                pred[idx]=np.where(ll>cut,b,a)
        report[split]=dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),
            gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
