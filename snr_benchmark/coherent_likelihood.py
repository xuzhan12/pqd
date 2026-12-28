"""Coherent conditional likelihood for weak interharmonics and flicker at 20 dB."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from snr_benchmark.damped_matching import (
    BASE, PHYS, JOINT, OUT as MATCH, Correction, build_model, filters, extract,
    FS, N, RECIPES, waveform, DEFAULT_DATA_DIR, add_noise, noisy_split, sha256)

OUT = Path("experiments/coherent_likelihood26_20db_seed42")
GROUPS = [((), (9,), (5,)), ((4,), (4,9), (4,5))]


def marginal(x, harmonic):
    t=torch.arange(N,device=x.device,dtype=x.dtype)/FS
    orders=x.new_tensor([1,3,5] if harmonic else [1])
    theta=(2*torch.pi*50)*orders[:,None]*t
    base=torch.cat([theta.cos(),theta.sin()])
    coeff=(2/N)*(x@base.T)
    base_amp=coeff[:,[0,len(orders)]].norm(dim=1,keepdim=True).clamp_min(.01)
    coeff[:,0]/=base_amp[:,0]
    coeff[:,len(orders)]/=base_amp[:,0]
    template=coeff@base
    residual=x-template
    var=template.square().mean(1)/100
    # Uniform discrete frequency, uniform phase, uniform amplitude; midpoint quadrature.
    mag=torch.fft.rfft(residual).abs()[:,[35,45,55,65]]
    amplitudes=x.new_tensor(.005)+(torch.arange(48,device=x.device)+.5)*(.014/48)
    k=mag[:,None,:]*amplitudes[None,:,None]/var[:,None,None]
    likelihood=torch.special.i0e(k).log()+k-amplitudes.square()[None,:,None]*N/(4*var[:,None,None])
    tone=torch.logsumexp(likelihood.flatten(1),1)-math.log(48*4)
    # Paired AM sidebands share one modulation frequency, amplitude and phase.
    rate=5+(torch.arange(45,device=x.device)+.5)/3
    angle=2*torch.pi*rate[:,None]*t
    c,s=angle.cos(),angle.sin()
    y=residual*template
    yc,ys=y@c.T,y@s.T
    w=template.square()
    cc,ss,cs=w@c.square().T,w@s.square().T,w@(c*s).T
    # Remove phase tangent from the modulation templates (unknown carrier phase).
    dcarrier=coeff[:,len(orders),None]*base[0]-coeff[:,0,None]*base[len(orders)]
    if harmonic:
        nuisance=torch.cat([dcarrier[:,None],base[[1,2,4,5]][None].expand(len(x),-1,-1)],1)
    else:
        nuisance=dcarrier[:,None]
    nuisance=nuisance/nuisance.norm(dim=2,keepdim=True).clamp_min(.01)
    weighted=nuisance*template[:,None]
    pc,ps=weighted@c.T,weighted@s.T
    cc-=pc.square().sum(1)
    ss-=ps.square().sum(1)
    cs-=(pc*ps).sum(1)
    phase=2*torch.pi*torch.arange(32,device=x.device)/32
    cp,sp=phase.cos(),phase.sin()
    dot=yc[:,:,None]*cp+ys[:,:,None]*sp
    gram=cc[:,:,None]*cp.square()+ss[:,:,None]*sp.square()+2*cs[:,:,None]*cp*sp
    amp=.01+(torch.arange(24,device=x.device)+.5)*(.05/24)
    ll=(dot[:,:,:,None]*amp-.5*gram[:,:,:,None]*amp.square())/var[:,None,None,None]
    flick=torch.logsumexp(ll.flatten(1),1)-math.log(45*32*24)
    return torch.stack([torch.zeros_like(tone),tone,flick],1)


def main():
    ck,prev,fit,matched=[torch.load(p,map_location="cuda",weights_only=True) for p in
              (BASE/"best.pt",PHYS/"head.pt",JOINT/"head.pt",MATCH/"head.pt")]
    rep=build_model("dual_spectral_bands",26).cuda().eval()
    rep.load_state_dict(ck["model"])
    old_head,joint=[Correction(len(a["mean"])).cuda().eval() for a in (prev,fit)]
    old_head.load_state_dict(prev["head"])
    joint.load_state_dict(fit["model"])
    det=nn.Sequential(nn.Linear(len(matched["mean"]),48),nn.SiLU(),nn.Linear(48,1)).cuda().eval()
    det.load_state_dict(matched["detector"])
    bank=filters("cuda")
    tags=torch.tensor([6 in r for r in RECIPES],device="cuda")
    hashes=json.loads((MATCH/"metrics.json").read_text())["data_sha256"]
    ids=[[RECIPES.index(r) for r in group] for group in GROUPS]

    @torch.no_grad()
    def load(split):
        if split=="fresh":
            rr,nr=[np.random.default_rng(s) for s in np.random.SeedSequence(20261231).spawn(2)]
            y=rr.permutation(np.repeat(np.arange(26),300))
            t=np.arange(N)/FS
            x=add_noise(np.stack([waveform(RECIPES[k],rr,t) for k in y]),20,nr)
        else:
            x,y=noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
            assert sha256(x)==hashes[split]
        z,stats=extract(x,rep,ck,old_head,prev,joint,fit,bank)
        _,a,b=matched["choice"]
        z+=(a*det((stats-matched["mean"])/matched["std"])+b)*tags
        old_pred=z.argmax(1)
        candidates=[]
        for group,cls in enumerate(ids):
            subset=torch.isin(old_pred,torch.tensor(cls,device="cuda"))
            batch=torch.from_numpy(x[subset.cpu().numpy()])
            likelihood=torch.cat([marginal(w.cuda(),bool(group)) for w in batch.split(96)])
            candidates.append((subset,z[subset][:,cls],likelihood))
        return old_pred,candidates,torch.from_numpy(y).cuda()

    def classify(loaded,weights):
        old,candidates,y=loaded
        out=old.clone()
        for cls,(subset,logits,ll),a in zip(ids,candidates,weights):
            out[subset]=torch.tensor(cls,device="cuda")[((1-a)*logits+a*ll).argmax(1)]
        return out

    val=load("val")
    weights=[0.,0.]
    for idx in range(2):
        scores=[]
        for scale in (0.,.25,.5,.75,.9,1.):
            trial=weights.copy()
            trial[idx]=scale
            scores.append((int((classify(val,trial)==val[2]).sum()),-scale))
        weights[idx]=-max(scores)[1]
    report=dict(weights=weights,validation_correct=int((classify(val,weights)==val[2]).sum()),
                data_sha256=hashes,fresh_seed=20261231,device=torch.cuda.get_device_name())
    OUT.mkdir(exist_ok=True,parents=True)
    for split in ("test","fresh"):
        loaded=load(split)
        old,_,y=loaded
        if split=="test":
            np.testing.assert_array_equal(old.cpu(),np.load(MATCH/"test.npz")["y_pred"])
        pred=classify(loaded,weights)
        report[split]=dict(n=len(y),prior=int((old==y).sum()),correct=int((pred==y).sum()),
                           gained=int(((pred==y)&(old!=y)).sum()),lost=int(((pred!=y)&(old==y)).sum()))
        np.savez_compressed(OUT/(split+".npz"),y_true=y.cpu().numpy(),y_pred=pred.cpu().numpy())
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
