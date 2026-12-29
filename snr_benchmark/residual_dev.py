"""Dedicated development split for residual errors outside the oscillation pairs."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from snr_benchmark import frozen_fractional as model

SEED=6839201
OUT=Path("experiments/residual_dev26_20db")
if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    x,y=model.first.bands.trial.records(SEED)
    ev,bases=model.first.ctx.frozen_short(),model.notch.notch_harmonic.bank()
    cuts=json.loads((model.first.OUT/"metrics.json").read_text())["cuts"]
    cut=json.loads((model.notch.OUT/"metrics.json").read_text())["cut"]
    _,p=model.predict(x,ev,bases,cuts,cut)
    groups=Counter((int(i),int(j)) for i,j in zip(y,p) if i!=j)
    row=dict(dev_seed=SEED,n=len(y),correct=int(sum(y==p)),
             confusion={f"{a}_{b}":v for (a,b),v in groups.items()})
    np.savez_compressed(OUT/"dev.npz",y_true=y,y_pred=p)
    (OUT/"metrics.json").write_text(json.dumps(row,indent=2))
    print(row)
