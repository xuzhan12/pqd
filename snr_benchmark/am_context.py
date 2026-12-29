"""Matched continuous-window AM sideband likelihood with a frozen transient branch."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import full_tone, nested_context as ctx

OUT = Path("experiments/am_context26_20db")
PAIRS = [(0, 5), (4, 15), (8, 17), (2, 11), (10, 18), (12, 20)]


def score(x, rms):
    # Discard the RMS-event interval for step classes. In the generator all
    # steps and embedded pulses end before 0.18 s; 18 ms blocks are not needed.
    x = x.double()
    start = 1152 if rms else 0
    x = x[:, start:]
    n = x.shape[1]
    signs = 1-2*(torch.arange(n//64, device=x.device)%2)
    folded = x.reshape(len(x), -1, 64)*signs[None, :, None]
    template = folded.mean(1, keepdim=True)
    residual = ((folded-template)*template).reshape(len(x), -1)
    weight = template.square().expand_as(folded).reshape(len(x), -1)
    time = torch.arange(n, device=x.device, dtype=x.dtype)/ctx.FS
    freq = torch.arange(5, 20.001, .125, device=x.device, dtype=x.dtype)
    angle = 2*math.pi*freq[:, None]*time
    def center(a):
        a = a.reshape(-1, n//64, 64)
        return (a-a.mean(1, keepdim=True)).reshape(-1, n)
    c, s = center(angle.cos()), center(angle.sin())
    yc, ys = residual@c.T, residual@s.T
    cc, ss, cs = weight@c.square().T, weight@s.square().T, weight@(c*s).T
    phase = torch.arange(32, device=x.device, dtype=x.dtype)*2*math.pi/32
    cp, sp = phase.cos(), phase.sin()
    dot = yc[:,:,None]*cp+ys[:,:,None]*sp
    gram = cc[:,:,None]*cp.square()+ss[:,:,None]*sp.square()+2*cs[:,:,None]*cp*sp
    amp = .01+(torch.arange(24, device=x.device, dtype=x.dtype)+.5)*.05/24
    var = x.square().mean(1)/101
    ll = (dot[:,:,:,None]*amp-.5*gram[:,:,:,None]*amp.square())/var[:,None,None,None]
    return torch.logsumexp(ll.flatten(1),1)-math.log(len(freq)*32*24)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(device=torch.cuda.get_device_name(), fresh_seed=20270103, cuts={})
    ctx.AUDIT_SEED = report["fresh_seed"]
    for split in ("val","test","fresh"):
        x,y = ctx.records(split)
        with np.load(full_tone.OUT/f"{split}.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old = data["y_pred"]
        report[split] = {}
        for blocks in (1,2,4):
            pred = old.copy()
            if blocks > 1:
                for a,b in PAIRS:
                    idx = np.flatnonzero((old==a)|(old==b))
                    w = torch.from_numpy(x[idx,:blocks*ctx.N])
                    ll = torch.cat([score(v.cuda(),a in (2,10,12)) for v in w.split(32)]).cpu().numpy()
                    key = f"{blocks}_{a}"
                    if split=="val":
                        report["cuts"][key] = max((0.,-.5,.5), key=lambda cut: int(sum(np.where(ll>cut,b,a)==y[idx])))
                    pred[idx] = np.where(ll>report["cuts"][key],b,a)
            report[split][str(blocks*.2)] = dict(n=len(y), correct=int(sum(pred==y)),
                gained=int(sum((pred==y)&(old!=y))), lost=int(sum((pred!=y)&(old==y))))
            np.savez_compressed(OUT/f"{split}_{blocks}.npz", y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
