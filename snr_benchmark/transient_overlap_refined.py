"""Independent high-resolution audit of population overlap at the fixed 20 dB SNR."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from snr_benchmark.transient_overlap import Record,FS,N,RECIPES,waveform

OUT=Path("experiments/transient_overlap_refined26_20db")


def overlap(label,rng,t):
    rec=Record(rng)
    m=torch.as_tensor(waveform(RECIPES[label],rec,t),device="cuda")
    v0=m.square().mean()/100
    if label==0:
        # Reveal only the within-cell offsets of the 2 onset-generating uniforms.
        onset=FS*(.025+.05*rng.random()/64+(.04+.06*rng.random()/32)/2)
        shifts,counts=np.unique((5*np.arange(64)[:,None]+6*np.arange(32)).flatten(),return_counts=True)
    else:
        onset=FS*(rec.params[(.025,.075)]+rec.params[(.04,.10)]/2)
        shifts,counts=np.array([0]),np.array([1])
    j0=math.ceil(onset)
    ix=torch.as_tensor(shifts+j0,device="cuda")
    logp=torch.as_tensor(np.log(counts/counts.sum()),device="cuda",dtype=m.dtype)
    dt=(torch.arange(128,device="cuda")+j0-onset)/FS
    def grid(lo,hi,n):
        return lo+(hi-lo)*(torch.arange(n,device="cuda")+rng.random())/n
    tau,hz,a=grid(.001,.004,4),grid(500,1200,16),grid(.15,.7,16)
    h=((dt<5*tau[:,None])*torch.exp(-dt/tau[:,None]))[:,None,:]*torch.sin(2*math.pi*hz[:,None]*dt)[None,:,:]
    h=h.reshape(-1,len(dt))
    dist=h.square().sum(1)[None,:,None]*a.square()
    cross=(m.unfold(0,len(dt),1)[ix]@h.T)[:,:,None]*a
    dv=(dist+2*cross)/(100*N)
    v1=v0+dv
    # Separate the terms in log likelihood to avoid subtracting nearly equal energies.
    bias=-.5*(dist/v1+N*torch.log1p(dv/v0))+logp[:,None,None]
    results=[]
    for _ in range(4):
        noise=torch.randn(32,N,device="cuda")*v0.sqrt()
        dot=noise.unfold(1,len(dt),1)[:,ix]@h.T
        rss=noise.square().sum(1)[:,None,None,None]
        ll=rss*(.5*dv/(v0*v1))+dot[:,:,:,None]*(a/v1)+bias
        lr=ll.flatten(1).logsumexp(1)-math.log(len(h)*len(a))
        results.append(.5*lr.clamp(max=0).exp().mean())
    return float(torch.stack(results).mean())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seed=8103719
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    report=dict(seed=seed,latent_per_pair=1024,noise_per_latent=128,pairs={})
    for a,b in ((0,6),(1,13),(18,23)):
        e=np.array([overlap(a,rng,np.arange(N)/FS) for _ in range(report["latent_per_pair"])])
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
