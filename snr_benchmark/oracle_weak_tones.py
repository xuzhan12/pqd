"""Oracle feasibility audit on two disjoint weak-tone class pairs."""
import json
import math
from pathlib import Path

import torch

from data.generate_ieee1159_26 import FS,N,RECIPES
from snr_benchmark.tone_bound import TONE_FREQS,TONE_AMPLITUDES


def log_ratio(radius, energy, a, v0):
    # Noise variance includes the tone power under H1. Radius is from the
    # orthonormal sine/cosine projection, energy is the full residual norm squared.
    v1=v0+a.square()/200
    m=a*math.sqrt(N/2)
    arg=radius*m[:,None]/v1[:,None]
    mixture=torch.logsumexp(torch.special.i0e(arg).log()+arg,1)-math.log(len(TONE_FREQS))
    return (-N/2*torch.log1p((v1-v0)/v0)
            +energy*(v1-v0)/(2*v0*v1)-m.square()/(2*v1)+mixture)


def check_likelihood(device):
    t=torch.arange(N,device=device,dtype=torch.float64)/FS
    angles=2*math.pi*t[:,None]*t.new_tensor(TONE_FREQS)
    basis=torch.stack([angles.cos(),angles.sin()],-1)*math.sqrt(2/N)
    mat=basis.reshape(N,-1)
    torch.testing.assert_close(mat.T@mat,torch.eye(8,device=device,dtype=t.dtype))
    a=t.new_tensor([.008])
    v0=t.new_tensor([.005])
    v1=v0+a*a/200
    y=torch.randn_like(t)*math.sqrt(.005)
    projection=(y@mat).reshape(4,2)
    quick=log_ratio(projection.norm(dim=1)[None],y.square().sum()[None],a,v0)
    p=torch.arange(128,device=device,dtype=t.dtype)*2*math.pi/128
    signals=a*math.sqrt(N/2)*(basis[:,:,0,None]*p.cos()+basis[:,:,1,None]*p.sin())
    explicit=(-(y[:,None,None]-signals).square().sum(0)/(2*v1)
              +y.square().sum()/(2*v0)-N/2*torch.log(v1/v0))
    torch.testing.assert_close(quick[0],torch.logsumexp(explicit.flatten(),0)-math.log(explicit.numel()))


def main():
    torch.manual_seed(20270101)
    device=torch.device("cuda")
    check_likelihood(device)
    total=250000
    rows=[]
    for harmonic in (False,True):
        for tone in (False,True):
            errors=0
            for start in range(0,total,10000):
                n=min(10000,total-start)
                def unif(lo,hi):
                    return lo+(hi-lo)*torch.rand(n,device=device,dtype=torch.float64)
                a=unif(*TONE_AMPLITUDES)
                v0=torch.full_like(a,.005)
                if harmonic:
                    v0+=(unif(.04,.12).square()+unif(.02,.07).square())/200
                v=v0+a.square()/200 if tone else v0
                z=torch.randn(n,4,2,device=device,dtype=a.dtype)*v.sqrt()[:,None,None]
                if tone:
                    # Symmetry of the test permits fixing the true bin and phase.
                    z[:,0,0]+=a*math.sqrt(N/2)
                perp=torch.distributions.Chi2(torch.full_like(a,N-8)).sample()*v
                llr=log_ratio(z.norm(dim=2),z.square().sum((1,2))+perp,a,v0)
                errors+=int(((llr>0)!=tone).sum())
            rows.append(dict(harmonic=harmonic,tone=tone,n=total,errors=errors))
    risk=sum(r["errors"] for r in rows)/(4*total)
    lower=risk-math.sqrt(math.log(100)/(2*4*total))
    result=dict(seed=20270101,device=torch.cuda.get_device_name(),strata=rows,pair_error=risk,
                one_sided_confidence=.99,pair_error_lower=lower,
                overall_population_upper=1-4*lower/len(RECIPES),
                equivalent_expected_errors_lower=7800*4*lower/len(RECIPES))
    out=Path("experiments/oracle_weak_tones26_20db")
    out.mkdir(exist_ok=True,parents=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
