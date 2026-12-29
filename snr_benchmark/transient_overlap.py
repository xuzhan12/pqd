"""Post-hoc validation audit and ideal-observer overlap for transient-only pairs."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from data.generate_ieee1159_26 import FS,N,RECIPES,waveform
from snr_benchmark import fhscst_band_split as bands

OUT=Path("experiments/transient_overlap26_20db")


class Record:
    def __init__(self,rng):
        self.rng=rng
        self.choice=rng.choice
        self.params={}

    def uniform(self,lo,hi):
        v=self.rng.uniform(lo,hi)
        self.params[(lo,hi)]=v
        return v


def diagnose():
    with np.load(bands.REF/"val.npz") as d:
        y,p=d["y_true"],d["paired_complex"]
    rng=np.random.default_rng(np.random.SeedSequence(42).spawn(3)[1])
    np.testing.assert_array_equal(y,rng.permutation(np.repeat(np.arange(26),300)))
    ref=np.load("data/ieee1159_26_seed42/X_val.npy",mmap_mode="r")
    rows=[]
    for i,label in enumerate(y):
        rec=Record(rng)
        wave=waveform(RECIPES[label],rec,np.arange(N)/FS)
        np.testing.assert_array_equal(wave,ref[i])
        if label in (6,13,23):
            q=rec.params
            rows.append((q[(.15,.7)],q[(.001,.004)]*1000,p[i]!=label))
    rows=np.asarray(rows)
    report={}
    for name,j,edges in [("amplitude",0,[.15,.25,.4,.7]),("tau_ms",1,[1,2,3,4])]:
        report[name]=[]
        for lo,hi in zip(edges,edges[1:]):
            sel=(rows[:,j]>=lo)&(rows[:,j]<hi)
            report[name].append(dict(lo=lo,hi=hi,n=int(sel.sum()),missed=int(rows[sel,2].sum())))
    return report


def conditional(label,rng,t):
    rec=Record(rng)
    null=waveform(RECIPES[label],rec,t).astype(np.float64)
    m=torch.as_tensor(null,device="cuda",dtype=torch.float64)
    v0=m.square().mean()/100
    # Reveal the common background waveform, and exact onset when a sag
    # makes it observable. For a steady background reveal only grid offsets.
    if label==0:
        start=FS*(.025+.05*rng.random()/64)
        half=FS*(.04+.06*rng.random()/32)/2
        shifts,counts=np.unique((5*np.arange(64)[:,None]+6*np.arange(32)).flatten(),return_counts=True)
        onset=start+half
    else:
        onset=FS*(rec.params[(.025,.075)]+rec.params[(.04,.10)]/2)
        shifts,counts=np.array([0]),np.array([1])
    j0=math.ceil(onset)
    ix=torch.as_tensor(shifts+j0,device="cuda")
    lp=torch.as_tensor(np.log(counts/counts.sum()),device="cuda")
    dt=(torch.arange(128,device="cuda",dtype=m.dtype)+j0-onset)/FS
    def grid(lo,hi,n):
        return lo+(hi-lo)*(torch.arange(n,device="cuda",dtype=m.dtype)+rng.random())/n
    tau=grid(.001,.004,4)
    hz=grid(500,1200,8)
    a=grid(.15,.7,8)
    h=((dt<5*tau[:,None])*torch.exp(-dt/tau[:,None]))[:,None,:]*torch.sin(2*math.pi*hz[:,None]*dt)[None,:,:]
    h=h.reshape(-1,128)
    dist=h.square().sum(1)[None,:,None]*a.square()
    cross=(m.unfold(0,128,1)[ix]@h.T)[:,:,None]*a
    dv=(dist+2*cross)/(100*N)
    v1=v0+dv
    noise=torch.randn(128,N,device="cuda",dtype=m.dtype)*v0.sqrt()
    dot=noise.unfold(1,128,1)[:,ix]@h.T
    rss=noise.square().sum(1)[:,None,None,None]
    ll=.5*(rss*dv/(v0*v1)+(2*dot[:,:,:,None]*a-dist)/v1-N*torch.log1p(dv/v0))
    ll=ll+lp[None,:,None,None]
    lr=ll.flatten(1).logsumexp(1)-math.log(len(h)*len(a))
    return float(.5*lr.clamp(max=0).exp().mean())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seed=8103704
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    t=np.arange(N)/FS
    report=dict(seed=seed,latent_per_pair=128,noise_per_latent=128,
                device=torch.cuda.get_device_name(),validation=diagnose(),pairs={})
    for a,b in bands.PAIRS:
        e=np.array([conditional(a,rng,t) for _ in range(report["latent_per_pair"])])
        report["pairs"][f"{a}_{b}"]=dict(risk=e.mean(),se=e.std(ddof=1)/math.sqrt(len(e)))
    risks=list(report["pairs"].values())
    report["population_floor_estimate"]=sum(v["risk"] for v in risks)*2/26
    report["floor_monte_carlo_se"]=np.linalg.norm([v["se"] for v in risks])*2/26
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
