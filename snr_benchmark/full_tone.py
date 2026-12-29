"""All-window coherent likelihood on two steady-tone pairs, with matched predictions."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import nested_context as ctx

OUT=Path("experiments/full_tone26_20db")
BASE=Path("experiments/compound_onset26_20db")


def main():
    report={"audit_seed":20270103,"thresholds":{}}
    OUT.mkdir(parents=True,exist_ok=True)
    for split in ("val","test","fresh"):
        if split=="fresh":
            ctx.AUDIT_SEED=report["audit_seed"]
        x,y=ctx.records(split)
        with np.load(BASE/f"{split}.npz") as data:
            np.testing.assert_array_equal(y,data["y_true"])
            old=data["y_pred"]
        pred=old.copy()
        for a,b in [(0,9),(4,16)]:
            idx=np.flatnonzero((old==a)|(old==b))
            scores=torch.cat([ctx.tone_evidence(w.cuda()) for w in torch.from_numpy(x[idx]).split(128)]).cpu().numpy()
            key=str((a,b))
            if split=="val":
                best=np.sum(old[idx]==y[idx])
                report["thresholds"][key]=None
                for cut in (0.,-.5,.5,-1.,1.):
                    hits=np.sum(np.where(scores>cut,b,a)==y[idx])
                    if hits>best:
                        best=hits
                        report["thresholds"][key]=cut
            cut=report["thresholds"][key]
            if cut is not None:
                pred[idx]=np.where(scores>cut,b,a)
        delta=[set(ctx.RECIPES[i])^set(ctx.RECIPES[j]) for i,j in zip(y,old)]
        report[split]=dict(n=len(y),prior=int((old==y).sum()),correct=int((pred==y).sum()),
                           gained=int(((pred==y)&(old!=y)).sum()),lost=int(((old==y)&(pred!=y)).sum()),
                           prior_am_only=sum(d=={5} for d in delta))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
