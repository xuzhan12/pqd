"""Paired 0.2/0.4/0.8 s study, extra context restricted to weak-tone evidence."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from snr_benchmark.coherent_likelihood import (BASE, PHYS, JOINT, MATCH, GROUPS, OUT as COHERENT,
    Correction, build_model, filters, extract, marginal, FS,N,RECIPES,waveform,
    DEFAULT_DATA_DIR, add_noise, noisy_split, sha256)
from snr_benchmark.data import load_split
from snr_benchmark.tone_bound import TONE_FREQS,TONE_AMPLITUDES

OUT=Path("experiments/nested_context26_20db")
AUDIT_SEED=20270102


def records(split):
    if split=="fresh":
        latent,noise=np.random.SeedSequence(AUDIT_SEED).spawn(2)
        rng=np.random.default_rng(latent)
    else:
        index={"val":1,"test":2}[split]
        rng=np.random.default_rng(np.random.SeedSequence(42).spawn(3)[index])
        noise=np.random.SeedSequence([42,index,200])
    y=rng.permutation(np.repeat(np.arange(26),300))
    t=np.arange(4*N)/FS
    clean=np.stack([waveform(RECIPES[k],rng,t) for k in y])
    if split!="fresh":
        ref,labels=load_split(DEFAULT_DATA_DIR,split)
        np.testing.assert_array_equal(y,labels)
        np.testing.assert_array_equal(clean[:,:N],ref)
    # Independent Gaussian draws per block, the original per-sample power rule
    # applied within each block. All prefixes therefore have nominal 20 dB.
    tail_seeds=noise.spawn(3)
    for j,seed in enumerate([noise,*tail_seeds]):
        block=clean[:,j*N:(j+1)*N]
        block[:]=add_noise(block,20,np.random.default_rng(seed))
    if split!="fresh":
        ref,_=noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
        np.testing.assert_array_equal(clean[:,:N],ref)
    return clean,y


def frozen_short(*, physical_heads=True, backbone=BASE.name):
    ck,p,h,m=[torch.load(path,map_location="cuda",weights_only=True) for path in
              (BASE.parent/backbone/"best.pt",PHYS/"head.pt",JOINT/"head.pt",MATCH/"head.pt")]
    rep=build_model(backbone,26).cuda().eval()
    rep.load_state_dict(ck["model"])
    first,second=[Correction(len(a["mean"])).cuda().eval() for a in (p,h)]
    first.load_state_dict(p["head"])
    second.load_state_dict(h["model"])
    det=nn.Sequential(nn.Linear(len(m["mean"]),48),nn.SiLU(),nn.Linear(48,1)).cuda().eval()
    det.load_state_dict(m["detector"])
    bank=filters("cuda")
    tags=torch.tensor([6 in r for r in RECIPES],device="cuda")
    weights=json.loads((COHERENT/"metrics.json").read_text())["weights"]

    @torch.no_grad()
    def evaluate(x):
        z,s=extract(x,rep,ck,first,p,second,h,bank,physical_heads=physical_heads)
        _,a,b=m["choice"]
        z+=(a*det((s-m["mean"])/m["std"])+b)*tags
        pred=z.argmax(1)
        for group,labels in enumerate(GROUPS):
            ids=torch.tensor([RECIPES.index(r) for r in labels],device="cuda")
            ix=torch.where(torch.isin(pred,ids))[0]
            if not ix.numel():
                continue
            q=z[ix[:,None],ids]
            ll=torch.cat([marginal(w.cuda(),bool(group)) for w in torch.from_numpy(x[ix.cpu().numpy()]).split(96)])
            fused=(1-weights[group])*q+weights[group]*ll
            # Preserve winning group's previous peak logit across groups.
            z[ix[:,None],ids]=fused-fused.amax(1,keepdim=True)+q.amax(1,keepdim=True)
        return z
    return evaluate


def tone_evidence(w):
    # Post-event continuation only: four coherent Fourier projections; no
    # independent RMS/flicker/transient classifier has access to extended data.
    n=w.shape[1]
    bins=[int(round(f*n/FS)) for f in TONE_FREQS]
    spec=torch.fft.rfft(w)
    mag=spec[:,bins].abs()
    # Gaussian variance estimated from a high-frequency noise-only band.
    power=spec[:,int(2000*n/FS):int(3000*n/FS)].abs().square().median(1).values/(n*math.log(2))
    var=power[:,None,None].clamp_min(1e-7)
    lo,hi=TONE_AMPLITUDES
    amp=lo+(torch.arange(48,device=w.device)+.5)*(hi-lo)/48
    k=mag[:,None,:]*amp[None,:,None]/var
    return torch.logsumexp((torch.special.i0e(k).log()+k-n*amp[None,:,None].square()/(4*var)).flatten(1),1)-math.log(48*4)


def main():
    evaluate=frozen_short()
    tags=torch.tensor([9 in r for r in RECIPES],device="cuda")
    chosen={}
    result=dict(device=torch.cuda.get_device_name(),audit_seed=AUDIT_SEED,weights=chosen)
    OUT.mkdir(exist_ok=True,parents=True)
    for split in ("val","test","fresh"):
        x,y=records(split)
        short=np.ascontiguousarray(x[:,:N])
        z=evaluate(short)
        target=torch.tensor(y,device="cuda")
        prior=z.argmax(1)
        if split=="test":
            np.testing.assert_array_equal(prior.cpu(),np.load(COHERENT/"test.npz")["y_pred"])
        rows={}
        for length in (1,2,4):
            label=f"{length*.2:.1f}"
            if length==1:
                pred=prior
            else:
                e=torch.cat([tone_evidence(w.cuda()) for w in torch.from_numpy(x[:,N:length*N]).split(256)])
                if split=="val":
                    trial=(0.,.25,.5,1.,2.,4.)
                    chosen[label]=max(trial,key=lambda a:int(((z+a*e[:,None]*tags).argmax(1)==target).sum()))
                pred=(z+chosen[label]*e[:,None]*tags).argmax(1)
            rows[label]=dict(n=len(y),correct=int((pred==target).sum()),
                gained=int(((pred==target)&(prior!=target)).sum()),lost=int(((pred!=target)&(prior==target)).sum()),
                tone_indicator_errors=int((tags[pred]!=tags[target]).sum()))
            np.savez_compressed(OUT/f"{split}_{label}.npz",y_true=y,y_pred=pred.cpu().numpy())
        result[split]=dict(rows=rows,short_sha256=sha256(short),full_sha256=sha256(x))
        print(split,rows,flush=True)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
