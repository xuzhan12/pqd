"""Conditional short-window sideband likelihood in the presence of periodic notching."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import step_am as step
from snr_benchmark.step_am import FS,N,RECIPES,context

OUT=Path("experiments/notch_sideband26_20db")
FRESH_SEED=20270104


def notch_llr(x):
    # With only notching, alternate half cycles differ by sign. Profile the
    # unknown notch shape independently in each phase bin under both models.
    x=x.double()
    signs=1-2*(torch.arange(20,device=x.device)%2)
    cycles=x.reshape(-1,20,64)*signs[None,:,None]
    template=cycles.mean(1,keepdim=True)
    r=cycles-template
    time=torch.arange(N,device=x.device,dtype=x.dtype)/FS
    freq=torch.linspace(5,20,61,device=x.device,dtype=x.dtype)
    theta=2*torch.pi*freq[:,None]*time
    def centered(a):
        a=a.reshape(-1,20,64)
        return (a-a.mean(1,keepdim=True)).reshape(-1,N)
    c,s=centered(theta.cos()),centered(theta.sin())
    yr=(r*template).reshape(-1,N)
    w=template.expand_as(cycles).reshape(-1,N).square()
    yc,ys=yr@c.T,yr@s.T
    cc,ss,cs=w@c.square().T,w@s.square().T,w@(c*s).T
    phi=torch.arange(32,device=x.device,dtype=x.dtype)*(2*torch.pi/32)
    cp,sp=phi.cos(),phi.sin()
    dot=yc[:,:,None]*cp+ys[:,:,None]*sp
    gram=cc[:,:,None]*cp.square()+ss[:,:,None]*sp.square()+2*cs[:,:,None]*cp*sp
    depth=.01+(torch.arange(24,device=x.device,dtype=x.dtype)+.5)*(.05/24)
    logp=(dot[:,:,:,None]*depth-.5*gram[:,:,:,None]*depth.square())/(x.square().mean(1)[:,None,None,None]/101)
    return (torch.logsumexp(logp.flatten(1),1)-math.log(61*32*24)).float()


def main():
    short=context.frozen_short()
    tone=json.loads((context.OUT/"metrics.json").read_text())["weights"]["0.8"]
    prev=json.loads((step.OUT/"metrics.json").read_text())["weights"]
    tags=torch.tensor([9 in r for r in RECIPES],device="cuda")
    pair=[RECIPES.index((8,)),RECIPES.index((5,8))]
    OUT.mkdir(exist_ok=True,parents=True)
    result=dict(device=torch.cuda.get_device_name(),fresh_seed=FRESH_SEED)
    for split in ("val","test","fresh"):
        if split=="fresh":
            context.AUDIT_SEED=FRESH_SEED
        x,y=context.records(split)
        z=short(np.ascontiguousarray(x[:,:N]))
        extra=torch.cat([context.tone_evidence(w.cuda()) for w in torch.from_numpy(x[:,N:]).split(256)])
        z+=tone*extra[:,None]*tags
        orig=z.argmax(1)
        old=orig.clone()
        for aa,bb in step.PAIRS:
            a,b=RECIPES.index(aa),RECIPES.index(bb)
            ix=torch.where((orig==a)|(orig==b))[0]
            batch=torch.from_numpy(x[ix.cpu().numpy(),:N])
            ll=torch.cat([step.evidence(w.cuda(),aa) for w in batch.split(64)])
            alpha=prev[f"{a}_{b}"]
            old[ix]=torch.where((1-alpha)*(z[ix,b]-z[ix,a])+alpha*ll>0,b,a)
        if split!="fresh":
            np.testing.assert_array_equal(old.cpu(),np.load(step.OUT/f"{split}.npz")["y_pred"])
        y=torch.from_numpy(y).cuda()
        a,b=pair
        ix=torch.where((old==a)|(old==b))[0]
        batch=torch.from_numpy(x[ix.cpu().numpy(),:N])
        ll=torch.cat([notch_llr(w.cuda()) for w in batch.split(64)])
        def predict(alpha):
            out=old.clone()
            out[ix]=torch.where((1-alpha)*(z[ix,b]-z[ix,a])+alpha*ll>0,b,a)
            return out
        if split=="val":
            result["weight"]=max((0.,.25,.5,.75,.9,1.),key=lambda alpha:int((predict(alpha)==y).sum()))
        pred=predict(result["weight"])
        result[split]=dict(n=len(y),correct=int((pred==y).sum()),previous=int((old==y).sum()),
                           gained=int(((pred==y)&(old!=y)).sum()),lost=int(((old==y)&(pred!=y)).sum()))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y.cpu().numpy(),y_pred=pred.cpu().numpy())
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
