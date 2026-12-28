"""Event-weighted harmonic regression and coherent sideband analysis, 20 dB."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark.physical_head import BASE, OUT as PHYS, physical
from snr_benchmark.sync_stft import Correction
from snr_benchmark.models import build_model
from snr_benchmark.data import DEFAULT_DATA_DIR, noisy_split, sha256

OUT = Path("experiments/joint_harmonic26_20db_seed42")


def basis(t, frequencies):
    angle = 2*torch.pi*frequencies[:,None]*t
    return torch.cat((angle.cos(),angle.sin()),0)


def components(x, return_residual=False):
    batch, n = x.shape
    t = torch.arange(n,device=x.device)/6400
    time = torch.arange(n,device=x.device)
    b = torch.arange(batch,device=x.device)
    carrier = basis(t,t.new_tensor([50]))
    phase = x @ carrier.T
    ref = (phase/phase.norm(dim=1,keepdim=True).clamp_min(1e-8)) @ carrier
    # Select a single RMS event by profiled least squares.
    starts = torch.arange(160,481,4,device=x.device)
    ends = starts[:,None]+torch.arange(256,641,4,device=x.device)
    def sums(z):
        s=F.pad(z.cumsum(-1),(1,0))
        return s[:,ends]-s[:,starts,None]
    d=sums((x-ref)*ref)
    e=sums(ref.square()).clamp_min(1)
    index=(d.square()/e).flatten(1).argmax(1)
    i,j=index//ends.shape[1],index%ends.shape[1]
    change=(d/e)[b,i,j]
    # Suppress spurious step fitting on unperturbed signals.
    gate=1+((change.abs()>.11)*change)[:,None]*((time>=starts[i,None])&(time<ends[i,j,None]))
    # Coherent half-cycle folding estimates the periodic waveform and suppresses
    # interharmonics. Estimate a notch from the outlier bins, refit harmonic tones.
    signs=(1-2*(torch.arange(20,device=x.device)%2))[None,:,None]
    g=gate.reshape(batch,20,64)
    template=(x.reshape(batch,20,64)*signs*g).sum(1)/g.square().sum(1).clamp_min(.01)
    H=basis(t[:64],t.new_tensor([50,150,250]))
    coef=template @ H.T / 32
    for _ in range(3):
        diff=template-coef@H
        scale=diff.abs().median(1,keepdim=True).values.clamp_min(.008)
        w=(2.5*scale/diff.abs().clamp_min(1e-7)).clamp_max(1)
        wh=w[:,None]*H
        coef=torch.linalg.solve(wh@H.T,(wh@template[:,:,None])).squeeze(-1)
    harmonic=coef.reshape(batch,2,3).norm(dim=1)
    diff=template-coef@H
    notch=diff.abs().topk(8).values
    periodic=(template[:,None]*signs*g).reshape(batch,n)
    r=x-periodic
    # Simultaneous regression at four candidate interharmonic frequencies.
    B=basis(t,t.new_tensor([175,225,275,325]))
    design=B[None]*gate[:,None]
    beta=torch.linalg.solve(design@design.transpose(1,2),design@r[:,:,None]).squeeze(-1)
    tones=beta.reshape(batch,2,4).norm(dim=1)
    r=r-(beta[:,None]@design).squeeze(1)
    # For each candidate modulation rate fit the quadrature sideband pair.
    rates=torch.linspace(5,20,31,device=x.device)
    mod=basis(t,rates)
    w=periodic.square()
    co,si=mod.chunk(2)
    cc,ss,cs=w@co.square().T,w@si.square().T,w@(co*si).T
    yc,ys=(r*periodic)@co.T,(r*periodic)@si.T
    det=(cc*ss-cs.square()).clamp_min(.01)
    a,h=(ss*yc-cs*ys)/det,(cc*ys-cs*yc)/det
    score=a*yc+h*ys
    k=score.argmax(1)
    r=r-periodic*(a[b,k,None]*co[k]+h[b,k,None]*si[k])
    features=[change[:,None],harmonic,notch,tones,tones.max(1,keepdim=True).values,
              score,torch.sqrt(a[b,k].square()+h[b,k].square())[:,None]]
    # Local transient energy and signed pulse amplitude at several durations.
    for size in (8,16,32,64):
        blocks=r.unfold(1,size,max(1,size//8))
        features.extend((blocks.mean(-1).abs().amax(1,keepdim=True),
                         blocks.square().mean(-1).amax(1,keepdim=True)))
    values = torch.cat(features,1)
    if return_residual:
        return values, r, (starts[i] + ends[i,j]) / 2, change
    return values


def main():
    torch.manual_seed(42)
    ck=torch.load(BASE/"best.pt",map_location="cuda",weights_only=True)
    net=build_model("dual_spectral_bands",26).cuda().eval()
    net.load_state_dict(ck["model"])
    prev=torch.load(PHYS/"head.pt",map_location="cuda",weights_only=True)
    head=Correction(len(prev["mean"])).cuda().eval()
    head.load_state_dict(prev["head"])
    hashes=json.loads((BASE/"metrics.json").read_text())["data_sha256"]
    @torch.no_grad()
    def load(split):
        x,y=noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
        assert sha256(x)==hashes[split]
        features,prior=[],[]
        for batch in torch.from_numpy(x).split(128):
            w=batch.cuda()
            features.append(components(w))
            z=net((w-ck["mean"])/ck["std"])["logits"]
            prior.append(z+head((torch.cat((z,physical(w)),1)-prev["mean"])/prev["std"]))
        return torch.cat(features),torch.cat(prior),torch.from_numpy(y).cuda()
    train,_,y=load("train")
    val,z,yv=load("val")
    mean,sd=train.mean(0),train.std(0).clamp_min(1e-6)
    train,val=(train-mean)/sd,(val-mean)/sd
    model=Correction(train.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=int((z.argmax(1)==yv).sum())
    chosen_epoch,weight,state=0,0.,None
    for epoch in range(1,101):
        model.train()
        for idx in torch.randperm(len(y),device="cuda").split(256):
            loss=F.cross_entropy(model(train[idx]),y[idx],label_smoothing=.01)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            evidence=model(val)
            for scale in (.25,.5,1.,2.,4.):
                score=int(((z+scale*evidence).argmax(1)==yv).sum())
                if score>best:
                    best,chosen_epoch,weight=score,epoch,scale
                    state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        if epoch-chosen_epoch>=15:
            break
    feats,z,yt=load("test")
    if state is not None:
        model.load_state_dict(state)
    with torch.no_grad():
        pred=(z+weight*model((feats-mean)/sd)).argmax(1)
    old=z.argmax(1)
    np.testing.assert_array_equal(old.cpu(),np.load(PHYS/"predictions.npz")["y_pred"])
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(seed=42,device=torch.cuda.get_device_name(),n=len(yt),correct=int((pred==yt).sum()),
                previous_correct=int((old==yt).sum()),gained=int(((pred==yt)&(old!=yt)).sum()),
                lost=int(((pred!=yt)&(old==yt)).sum()),val_correct=best,best_epoch=chosen_epoch,
                weight=weight,data_sha256=hashes)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    torch.save(dict(model=state,mean=mean.cpu(),std=sd.cpu(),weight=weight),OUT/"head.pt")
    np.savez_compressed(OUT/"predictions.npz",y_true=yt.cpu().numpy(),y_pred=pred.cpu().numpy())
    print(report)


if __name__=="__main__":
    main()
