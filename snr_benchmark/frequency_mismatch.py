"""One-factor-at-a-time frequency offsets on paired 20 dB steady segments."""
import csv
import json
import platform
from pathlib import Path
import numpy as np
import torch
from snr_benchmark import paired_fhscst as fh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments"/"fhscst_frequency_mismatch"
OUT.mkdir(exist_ok=True)
TONE=300
SEED=2751901
old=json.loads((ROOT/"experiments/fhscst_detection26_20db/metrics.json").read_text())
AM_CUT=next(v[4] for v in old if v[:4]==["val",12,"paired_complex",.01])
with (ROOT/"experiments/ch3_paired_validation_20db/tones.csv").open() as handle:
    TONE_CUT=next(float(v["cut"]) for v in csv.DictReader(handle) if v["split"]=="val" and v["seconds"]=="2.4")

def arr(x):
    return torch.as_tensor(x,dtype=torch.float64,device="cuda")

def amplitude(x,f,t):
    return 2*(x*torch.exp(-2j*np.pi*f*t)).mean(1).abs()

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)

def run():
    rng=np.random.default_rng(SEED)
    t=arr(np.arange(1280,15360)/6400)
    mains=[]
    tones=[]
    for bg in (0,4):
        data={}
        for start in range(0,TONE,12):
            def draw(a,b):
                return arr(rng.uniform(a,b,(12,1)))
            phase,p3,p5,pm,pt=[draw(0,2*np.pi) for _ in range(5)]
            a3,a5=draw(.04,.12),draw(.02,.07)
            def carrier(f):
                th=2*np.pi*f*t+phase
                base=th.sin()
                if bg:
                    base+=a3*(3*th+p3).sin()+a5*(5*th+p5).sin()
                return base
            clean=carrier(50)
            noise=arr(rng.normal(size=clean.shape)).reshape(12,11,1280)
            noise=(noise*clean.reshape(12,11,1280).square().mean(-1,keepdim=True).sqrt()/10).reshape_as(clean)
            depth,fm,at=draw(.01,.06),draw(5,20),draw(.005,.019)
            for f in (49.5,49.8,49.9,49.95,49.98,50.,50.02,50.05,50.1,50.2,50.5):
                base=carrier(f)
                null=base+noise
                delta=base*depth*(2*np.pi*fm*t+pm).sin()
                y=fh.row_scores(torch.cat([null,null+delta]))[:,2,0]
                resid=fh.synchronous_residual(null)
                diff=fh.synchronous_residual(null+delta)-resid
                fields=[(y[:12]>AM_CUT),(y[12:]>AM_CUT),
                        amplitude(resid,f,t).square()/2,
                        amplitude(diff,f-fm,t)/amplitude(delta,f-fm,t),
                        amplitude(diff,f+fm,t)/amplitude(delta,f+fm,t)]
                data.setdefault(f,[]).append(torch.stack(fields,1).cpu().numpy())
            null=clean+noise
            fp=(fh.row_scores(null)[:,2,1]>TONE_CUT).sum().item()
            for freq in (175,225,275,325):
                for shift in (-5,-2,-1,-.5,-.25,-.1,0,.1,.25,.5,1,2,5):
                    x=null+at*(2*np.pi*(freq+shift)*t+pt).sin()
                    scores=fh.row_scores(x)[:,2,1]
                    key=(freq,shift)
                    tp=int((scores>TONE_CUT).sum())
                    counts=data.setdefault(key,[0,0])
                    counts[0]+=tp
                    counts[1]+=int(fp)
        for key,parts in data.items():
            if isinstance(key,tuple):
                tones.append(dict(background=bg,nominal=key[0],offset=key[1],tp=parts[0],fp=parts[1],n=TONE))
            else:
                vals=np.concatenate(parts)
                mains.append(dict(background=bg,actual_hz=key,n=TONE,fp=int(vals[:,0].sum()),tp=int(vals[:,1].sum()),
                    median_carrier_power=np.median(vals[:,2]),median_lower_retention=np.median(vals[:,3]),
                    median_upper_retention=np.median(vals[:,4])))
        print("completed mismatch background",bg,flush=True)
    save("mains.csv",mains)
    save("tones.csv",tones)
    (OUT/"metadata.json").write_text(json.dumps(dict(seed=SEED,am_cut=AM_CUT,tone_cut=TONE_CUT,
        fs=6400,steady_samples=14080,nominal_snr=20,python=platform.python_version(),torch=torch.__version__,
        numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),indent=2))

if __name__=="__main__":
    run()
