"""Joint AM, tone and short transient decisions for overlapping label groups."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import am_context as am, nested_context as ctx, onset_bank
from snr_benchmark.joint_harmonic import components

OUT = Path("experiments/joint_context26_20db")


def classify(group, x):
    short = x[:, :ctx.N].contiguous()
    a = am.score(x, group==10)
    zero = torch.zeros_like(a)
    if group == 8:
        # Fit odd harmonics on the first window with robust notch rejection.
        features = components(short)
        harmonic = features[:, 2:4].norm(dim=1)
        return torch.stack((zero, a, a+600*(harmonic-.034)), 1)
    if group == 10:
        transient = onset_bank.evidence(short, True)
        return torch.stack((zero, a, a+transient), 1)
    tone = ctx.tone_evidence(x)
    if group == 4:
        return torch.stack((zero, a, tone), 1)
    transient = onset_bank.evidence(short, False)
    return torch.stack((zero, a, tone, transient), 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = [(0,5,9,6), (4,15,16), (8,17,22), (10,18,23)]
    report = dict(device=torch.cuda.get_device_name(), fresh_seed=20270103, offsets={})
    ctx.AUDIT_SEED = report["fresh_seed"]
    for split in ("val","test","fresh"):
        x,y = ctx.records(split)
        with np.load(am.OUT/f"{split}_4.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old = data["y_pred"]
        pred = old.copy()
        for labels in groups:
            group = labels[0]
            idx = np.flatnonzero(np.isin(old,labels))
            w = torch.from_numpy(x[idx])
            scores = torch.cat([classify(group,v.cuda()) for v in w.split(24)]).cpu().numpy()
            classes = np.array(labels)
            if split=="val":
                offset = np.zeros(len(labels))
                for k in range(1,len(labels)):
                    def hits(value):
                        v = offset.copy()
                        v[k] = value
                        return sum(classes[(scores+v).argmax(1)]==y[idx])
                    offset[k] = max((0.,-.5,.5,-1.,1.), key=hits)
                new = classes[(scores+offset).argmax(1)]
                report["offsets"][group] = offset.tolist() if sum(new==y[idx])>=sum(old[idx]==y[idx]) else None
            offset = report["offsets"][group]
            if offset is not None:
                pred[idx] = classes[(scores+offset).argmax(1)]
        report[split] = dict(n=len(y), correct=int(sum(pred==y)), prior=int(sum(old==y)),
            gained=int(sum((pred==y)&(old!=y))), lost=int(sum((pred!=y)&(old==y))))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
