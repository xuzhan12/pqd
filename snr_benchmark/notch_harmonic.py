"""Short-window odd harmonic evidence after profiling periodic notch geometry."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import weighted_am, am_context, nested_context as ctx

OUT = Path("experiments/notch_harmonic26_20db")


def bank():
    t = torch.arange(64,device="cuda",dtype=torch.float64)
    angle = 2*torch.pi*50*t/ctx.FS
    h = torch.stack([fn(order*angle) for order in (1,3,5) for fn in (torch.cos,torch.sin)],1)
    start,width,level = torch.meshgrid(t, t.new_tensor([2,3,4,5,6]), torch.linspace(.35,.75,9,device=t.device,dtype=t.dtype),indexing="ij")
    inside = (t-start.reshape(-1,1))%64<width.reshape(-1,1)
    design = (1+inside*(level.reshape(-1,1)-1))[:,:,None]*h
    return [torch.linalg.qr(design[:,:,:k]).Q for k in (2,6)]


def score(x, bases):
    folded = (x.double().reshape(len(x),20,64)*(1-2*(torch.arange(20,device=x.device)%2))[None,:,None]).mean(1)
    # Profile both models separately. Effective noise variance after 20 half-cycles.
    fitted = [((folded@q).square().sum(2)).amax(0) for q in bases]
    return (fitted[1]-fitted[0])/(2*x.square().mean(1)/(101*20))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bases = bank()
    report = dict(device=torch.cuda.get_device_name(),fresh_seed=20270103)
    ctx.AUDIT_SEED = report["fresh_seed"]
    for split in ("val","test","fresh"):
        x,y = ctx.records(split)
        with np.load(weighted_am.OUT/f"{split}.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old = data["y_pred"]
        idx = np.flatnonzero(np.isin(old,[8,17,22]))
        w = torch.from_numpy(x[idx])
        h = torch.cat([score(v[:,:ctx.N].cuda(),bases) for v in w.split(32)]).cpu().numpy()
        a = torch.cat([am_context.score(v.cuda(),False) for v in w.split(32)]).cpu().numpy()
        def decide(cut):
            return np.where(h>cut,22,np.where(a>0,17,8))
        if split=="val":
            cut = max((12,16,20,24,28,32),key=lambda k:sum(decide(k)==y[idx]))
            report["cut"] = cut if sum(decide(cut)==y[idx])>=sum(old[idx]==y[idx]) else None
        pred = old.copy()
        if report["cut"] is not None:
            pred[idx] = decide(report["cut"])
        report[split] = dict(n=len(y),prior=int(sum(old==y)),correct=int(sum(pred==y)),
            gained=int(sum((pred==y)&(old!=y))),lost=int(sum((pred!=y)&(old==y))))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
