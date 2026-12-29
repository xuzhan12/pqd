"""Extend onset likelihood to sag + harmonics + AM with/without oscillation."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import onset_bank as onset
from data.generate_ieee1159_26 import RECIPES

OUT=Path("experiments/compound_onset26_20db")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    a,b=[RECIPES.index(r) for r in ((1,4,5),(1,4,5,6))]
    report={"pair":[a,b],"audit_seed":20270103,"device":torch.cuda.get_device_name()}
    for split in ("val","test","fresh"):
        prior=np.load(onset.OUT/f"{split}.npz")
        old=prior["y_pred"]
        if split=="fresh":
            onset.step.context.AUDIT_SEED=report["audit_seed"]
            x,y=onset.step.context.records(split)
            x=x[:,:1280]
        else:
            x,y=onset.noisy_split(onset.DEFAULT_DATA_DIR,split,"20dB",42)
        np.testing.assert_array_equal(y,prior["y_true"])
        ix=np.flatnonzero((old==a)|(old==b))
        scores=torch.cat([onset.evidence(w.cuda(),True) for w in torch.from_numpy(x[ix]).split(32)]).cpu().numpy()
        if split=="val":
            best=int((old[ix]==y[ix]).sum())
            report["threshold"]=None
            for cut in (0.,-.5,.5,-1.,1.):
                hits=int((np.where(scores>cut,b,a)==y[ix]).sum())
                if hits>best:
                    best=hits
                    report["threshold"]=cut
        pred=old.copy()
        if report["threshold"] is not None:
            pred[ix]=np.where(scores>report["threshold"],b,a)
        report[split]=dict(n=len(y),correct=int((pred==y).sum()),previous=int((old==y).sum()),
                           gained=int(((pred==y)&(old!=y)).sum()),lost=int(((pred!=y)&(old==y)).sum()))
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,y_pred=pred)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
