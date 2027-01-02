"""Damped sinusoid matching on the event-weighted harmonic residual."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.generate_ieee1159_26 import FS,N,RECIPES,waveform
from snr_benchmark.joint_harmonic import BASE,PHYS,OUT as JOINT,Correction,build_model,components,physical
from snr_benchmark.data import DEFAULT_DATA_DIR,add_noise,noisy_split,sha256

OUT = Path("experiments/damped_matching26_20db_seed42")


def filters(device):
    t = torch.arange(128,device=device)/FS
    hz = torch.arange(500,1201,50,device=device)
    tau = t.new_tensor([.001,.002,.003,.004])
    phase = 2*torch.pi*hz[:,None]*t
    waves = torch.stack([phase.cos(),phase.sin()],1)
    bank = waves[:,None]*torch.exp(-t/tau[:,None])[None,:,None,:]
    # Orthonormal quadrature pair for phase-invariant projection energy.
    q,_ = torch.linalg.qr(bank.transpose(-1,-2))
    return q.transpose(-1,-2).reshape(-1,1,128).contiguous()


def transient_features(r,mid,change,bank):
    scores=F.conv1d(r[:,None],bank,stride=1)
    scores=scores.reshape(len(r),15,4,2,-1).square().sum(3)
    noise=(r-r.median(1,keepdim=True).values).abs().median(1).values/.67449
    scores=scores/noise.clamp_min(.01)[:,None,None,None].square()
    t=torch.arange(scores.shape[-1],device=r.device)
    # Generator places transients at the center of the RMS event, or in
    # the same broad plausible interval when there is no visible RMS step.
    allowed=(t>=287)&(t<=804)
    broad=scores[:,:,:,allowed]
    near=(t[None]-mid[:,None]).abs()<20
    local=scores.masked_fill(~near[:,None,None],0)
    return torch.cat([broad.amax((-1,-2)),local.amax((-1,-2)),
                      broad.amax((1,3)),local.amax((1,3)),change.abs()[:,None]],1).log1p()


@torch.no_grad()
def extract(x,rep,ck,old,prev,joint,fit,bank,*,physical_heads=True):
    logits,stats=[],[]
    for batch in torch.from_numpy(x).split(64):
        w=batch.cuda()
        z=rep((w-ck['mean'])/ck['std'])
        if isinstance(z,dict): z=z['logits']
        if physical_heads:
            z=z+old((torch.cat((z,physical(w)),1)-prev["mean"])/prev["std"])
        vals,r,mid,change=components(w,return_residual=True)
        logits.append(z+fit["weight"]*joint((vals-fit["mean"])/fit["std"]))
        stats.append(transient_features(r,mid,change,bank))
    return torch.cat(logits),torch.cat(stats)


def main():
    torch.manual_seed(42)
    OUT.mkdir(parents=True,exist_ok=True)
    ck,prev,fit=[torch.load(p,map_location="cuda",weights_only=True) for p in
                (BASE/"best.pt",PHYS/"head.pt",JOINT/"head.pt")]
    rep=build_model("dual_spectral_bands",26).cuda().eval()
    rep.load_state_dict(ck["model"])
    old,joint=[Correction(len(a["mean"])).cuda().eval() for a in (prev,fit)]
    old.load_state_dict(prev["head"])
    joint.load_state_dict(fit["model"])
    bank=filters("cuda")
    hashes=json.loads((BASE/"metrics.json").read_text())["data_sha256"]
    def load(split):
        if split=="fresh":
            rng,noise=[np.random.default_rng(s) for s in np.random.SeedSequence(20261230).spawn(2)]
            y=rng.permutation(np.repeat(np.arange(26),300))
            t=np.arange(N)/FS
            x=add_noise(np.stack([waveform(RECIPES[k],rng,t) for k in y]),20,noise)
        else:
            x,y=noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
            assert sha256(x)==hashes[split]
        z,s=extract(x,rep,ck,old,prev,joint,fit,bank)
        return z,s,torch.from_numpy(y).long().cuda()
    zt,tr,yt=load("train")
    zv,va,yv=load("val")
    tags=torch.tensor([6 in r for r in RECIPES],device="cuda")
    mean,sd=tr.mean(0),tr.std(0).clamp_min(1e-5)
    detector=nn.Sequential(nn.Linear(tr.shape[1],48),nn.SiLU(),nn.Linear(48,1)).cuda()
    opt=torch.optim.AdamW(detector.parameters(),lr=.002)
    best=int((zv.argmax(1)==yv).sum())
    choice=(0,0.,0.)
    state=None
    for epoch in range(1,61):
        for idx in torch.randperm(len(tr),device="cuda").split(256):
            s=detector((tr[idx]-mean)/sd).flatten()
            loss=F.binary_cross_entropy_with_logits(s,tags[yt[idx]].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            s=detector((va-mean)/sd)
            for weight in (.5,1.,2.,4.):
                for bias in (-1.,0.,1.):
                    pred=(zv+(weight*s+bias)*tags).argmax(1)
                    acc=int((pred==yv).sum())
                    if acc>best:
                        best,choice=acc,(epoch,weight,bias)
                        state={k:v.cpu().clone() for k,v in detector.state_dict().items()}
        if epoch-choice[0]>=12:
            break
    if state:
        detector.load_state_dict(state)
    report=dict(choice=choice,val_correct=best,data_sha256=hashes,device=torch.cuda.get_device_name(),fresh_seed=20261230)
    for split in ("test","fresh"):
        z,s,y=load(split)
        before=z.argmax(1)
        if split=="test":
            np.testing.assert_array_equal(before.cpu(),np.load(JOINT/"predictions.npz")["y_pred"])
        with torch.no_grad():
            pred=(z+(choice[1]*detector((s-mean)/sd)+choice[2])*tags).argmax(1)
        report[split]=dict(n=len(y),correct=int((pred==y).sum()),prior=int((before==y).sum()),
                           gained=int(((pred==y)&(before!=y)).sum()),lost=int(((pred!=y)&(before==y)).sum()),
                           oscillatory_missed_before=int((tags[y]&~tags[before]).sum()),
                           oscillatory_missed_after=int((tags[y]&~tags[pred]).sum()))
        np.savez_compressed(OUT/(split+".npz"),y_true=y.cpu().numpy(),y_pred=pred.cpu().numpy())
    torch.save(dict(detector=state,choice=choice,mean=mean.cpu(),std=sd.cpu()),OUT/"head.pt")
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
