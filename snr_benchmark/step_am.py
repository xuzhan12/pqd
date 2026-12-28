"""Short-window AM likelihood conditional on a fitted RMS step and its nuisance parameters."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import nested_context as context
from data.generate_ieee1159_26 import N,FS,RECIPES

OUT=Path("experiments/step_am26_20db")
PAIRS=[((2,),(2,5)),((1,4),(1,4,5)),((3,7),(3,5,7))]


def evidence(x,kinds):
    x=x.double()
    t=torch.arange(N,device=x.device)
    phase=2*torch.pi*50*t.double()/FS
    carrier=torch.stack((phase.cos(),phase.sin()))
    b=torch.arange(len(x),device=x.device)
    v=x@carrier.T
    ref=(v/v.norm(dim=1,keepdim=True))@carrier
    starts=torch.arange(160,481,3,device=x.device)
    ends=starts[:,None]+torch.arange(256,641,3,device=x.device)
    def integrate(z):
        cum=F.pad(z.cumsum(1),(1,0))
        return cum[:,ends]-cum[:,starts,None]
    den=integrate(ref.square()).clamp_min(.01)
    dot=integrate((x-ref)*ref)
    k=(dot.square()/den).flatten(1).argmax(1)
    i,j=k//ends.shape[1],k%ends.shape[1]
    start,end=starts[i],ends[i,j]
    inside=((t>=start[:,None])&(t<end[:,None])).double()
    level=(dot/den)[b,i,j]
    weights=((t-start[:,None]).abs()>5)&((t-end[:,None]).abs()>5)
    if 7 in kinds:
        mid=(start+end)/2
        weights&=((t<mid[:,None]-12)|(t>mid[:,None]+45))
    weights=weights.double()
    orders=[1,3,5] if 4 in kinds else [1]
    ang=torch.stack([m*phase for m in orders])
    H=torch.cat((ang.cos(),ang.sin()))
    for _ in range(3):
        gain=1+level[:,None]*inside
        design=gain[:,None]*H
        wh=design*weights[:,None]
        coef=torch.linalg.solve(wh@design.transpose(1,2),wh@x[:,:,None]).squeeze(2)
        count=len(orders)
        scale=coef[:,[0,count]].norm(dim=1)
        coef[:,0]/=scale
        coef[:,count]/=scale
        wave=coef@H
        inside_w=weights*inside*wave
        level=(inside_w*(x-wave)).sum(1)/(inside_w*wave).sum(1).clamp_min(.01)
    gain=1+level[:,None]*inside
    template=gain*wave
    tangent=gain*(coef[:,count,None]*carrier[0]-coef[:,0,None]*carrier[1])
    nuisance=[tangent,inside*wave]
    if 4 in kinds:
        nuisance.extend(gain*h for h in H[[1,2,4,5]])
    U=torch.stack(nuisance,1)*weights[:,None]
    chol=torch.linalg.cholesky(U@U.transpose(1,2))
    # Whiten nuisance directions so projected energies are simple sums of squares.
    U=torch.linalg.solve_triangular(chol,U,upper=False)
    resid=weights*(x-template)
    resid=resid-((U@resid[:,:,None]).transpose(1,2)@U).squeeze(1)
    rate=torch.linspace(5,20,61,device=x.device,dtype=x.dtype)
    angle=2*torch.pi*rate[:,None]*t/FS
    c,s=angle.cos(),angle.sin()
    tw=template*weights
    cc,ss,cs=tw.square()@c.square().T,tw.square()@s.square().T,tw.square()@(c*s).T
    pc,ps=(U*tw[:,None])@c.T,(U*tw[:,None])@s.T
    cc-=pc.square().sum(1)
    ss-=ps.square().sum(1)
    cs-=(pc*ps).sum(1)
    yc,ys=(resid*tw)@c.T,(resid*tw)@s.T
    ph=torch.arange(32,device=x.device,dtype=x.dtype)*2*torch.pi/32
    cp,sp=ph.cos(),ph.sin()
    gram=cc[:,:,None]*cp.square()+ss[:,:,None]*sp.square()+2*cs[:,:,None]*cp*sp
    proj=yc[:,:,None]*cp+ys[:,:,None]*sp
    amp=.01+(torch.arange(24,device=x.device,dtype=x.dtype)+.5)*(.05/24)
    var=x.square().mean(1)/101
    ll=(proj[:,:,:,None]*amp-.5*gram[:,:,:,None]*amp.square())/var[:,None,None,None]
    return (torch.logsumexp(ll.flatten(1),1)-math.log(61*32*24)).float()


def main():
    evaluate=context.frozen_short()
    tags=torch.tensor([9 in r for r in RECIPES],device="cuda")
    tone_weight=json.loads((context.OUT/"metrics.json").read_text())["weights"]["0.8"]
    alpha={}
    result=dict(weights=alpha,new_seed=20270103,device=torch.cuda.get_device_name())
    OUT.mkdir(exist_ok=True,parents=True)
    for split in ("val","test","fresh"):
        if split=="fresh":
            context.AUDIT_SEED=result["new_seed"]
        x,y=context.records(split)
        z=evaluate(np.ascontiguousarray(x[:,:N]))
        e=torch.cat([context.tone_evidence(w.cuda()) for w in torch.from_numpy(x[:,N:]).split(256)])
        z+=tone_weight*e[:,None]*tags
        old=z.argmax(1)
        if split in ("val","test"):
            np.testing.assert_array_equal(old.cpu(),np.load(context.OUT/f"{split}_0.8.npz")["y_pred"])
        pred=old.clone()
        target=torch.from_numpy(y).cuda()
        for pair in PAIRS:
            ia,ib=[RECIPES.index(tag) for tag in pair]
            keep=(old==ia)|(old==ib)
            idx=torch.where(keep)[0]
            ll=torch.cat([evidence(batch.cuda(),pair[0]) for batch in torch.from_numpy(x[idx.cpu().numpy(),:N]).split(64)])
            prior=z[idx,ib]-z[idx,ia]
            key=str(ia)+"_"+str(ib)
            def decide(w):
                return torch.where((1-w)*prior+w*ll>0,ib,ia)
            if split=="val":
                alpha[key]=max((0.,.25,.5,.75,.9,1.),key=lambda w:int((decide(w)==target[idx]).sum()))
            pred[idx]=decide(alpha[key])
        result[split]=dict(n=len(y),correct=int((pred==target).sum()),prior=int((old==target).sum()),
                           gained=int(((pred==target)&(old!=target)).sum()),lost=int(((pred!=target)&(old==target)).sum()))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred.cpu().numpy())
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
