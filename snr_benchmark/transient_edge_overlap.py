"""Ideal-observer overlap retaining uncertainty about the two sampled sag edges."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from snr_benchmark.transient_overlap import Record,FS,N,RECIPES,waveform
from snr_benchmark import transient_overlap_refined as prior

OUT=Path("experiments/transient_edge_overlap26_20db")


class WithoutSag(Record):
    def uniform(self,lo,hi):
        draw=super().uniform(lo,hi)
        return 1. if (lo,hi)==(.15,.85) else draw


def overlap(label,rng,t):
    rec=WithoutSag(rng)
    base=torch.as_tensor(waveform(RECIPES[label],rec,t),device="cuda")
    level=rec.params[(.15,.85)]
    # Reveal which 32-sample interval contains each continuous parameter and
    # its within-2-sample offset. Each hidden index is conditionally uniform.
    def cells(value):
        return 32*math.floor(value/32)+value%2+2*np.arange(16)
    starts=cells(rec.params[(.025,.075)]*FS)
    durations=cells(rec.params[(.04,.10)]*FS)
    st,du=np.meshgrid(starts,durations,indexing="ij")
    st,du=st.flatten(),du.flatten()
    pos=torch.arange(N,device="cuda")
    lo=torch.as_tensor(np.ceil(st).astype(int),device="cuda")
    hi=torch.as_tensor(np.ceil(st+du).astype(int),device="cuda")
    m=base*(1+(level-1)*((pos>=lo[:,None])&(pos<hi[:,None])))
    v=m.square().mean(1)/100
    onset=st+du/2
    ix=torch.as_tensor(np.ceil(onset).astype(int),device="cuda")
    dt=(torch.arange(128,device="cuda")+math.ceil(onset[0])-onset[0])/FS
    def grid(lo,hi,n):
        return lo+(hi-lo)*(torch.arange(n,device="cuda")+rng.random())/n
    tau,hz,a=grid(.001,.004,4),grid(500,1200,12),grid(.15,.7,12)
    h=((dt<5*tau[:,None])*torch.exp(-dt/tau[:,None]))[:,None,:]*torch.sin(2*math.pi*hz[:,None]*dt)[None,:,:]
    h=h.reshape(-1,len(dt))
    ixwin=ix[:,None]+torch.arange(len(dt),device="cuda")
    own=m[torch.arange(len(ix),device="cuda")[:,None],ixwin]
    energy=h.square().sum(1)[None,:,None]*a.square()
    cross=(own@h.T)[:,:,None]*a
    dv=(energy+2*cross)/(100*N)
    v1=v[:,None,None]+dv
    bias=-.5*(energy/v1+N*torch.log1p(dv/v[:,None,None]))
    estimates=[]
    for _ in range(4):
        truth=torch.randint(len(ix),(16,),device="cuda")
        eps=torch.randn(len(truth),N,device="cuda")*v[truth,None].sqrt()
        y=m[truth]+eps
        rss=(y[:,None]-m[None]).square().sum(2)
        # Center null log densities before the mixture reduction for stability.
        l0=-.5*(rss/v+N*torch.log(v))
        l0=l0-l0.amax(1,keepdim=True)
        dot=(y[:,ixwin]-own)@h.T
        inc=rss[:,:,None,None]*(.5*dv/(v[:,None,None]*v1))+dot[:,:,:,None]*(a/v1)+bias
        l1=(inc+l0[:,:,None,None]).flatten(1).logsumexp(1)-math.log(len(h)*len(a))
        estimates.append(.5*(l1-l0.logsumexp(1)).clamp(max=0).exp().mean())
    return float(torch.stack(estimates).mean())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seed=8103725
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    report=dict(seed=seed,sag_latent_per_pair=1536,sag_noise_per_latent=64,pairs={})
    report["pairs"]["0_6"]=json.loads((prior.OUT/"metrics.json").read_text())["pairs"]["0_6"]
    t=np.arange(N)/FS
    for a,b in ((1,13),(18,23)):
        e=np.array([overlap(a,rng,t) for _ in range(report["sag_latent_per_pair"])])
        report["pairs"][f"{a}_{b}"]=dict(risk=e.mean(),se=e.std(ddof=1)/math.sqrt(len(e)))
        print(a,report["pairs"][f"{a}_{b}"],flush=True)
    rows=list(report["pairs"].values())
    risk=sum(r["risk"] for r in rows)*2/26
    se=np.linalg.norm([r["se"] for r in rows])*2/26
    report.update(error_floor_estimate=risk,mc_se=se,expected_errors_per_7800=risk*7800,
                  approx_one_sided_95_accuracy_ceiling=1-risk+1.645*se)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
