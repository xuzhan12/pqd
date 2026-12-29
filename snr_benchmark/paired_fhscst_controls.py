"""Same-duration direct coherent baseline and paired audit for the selected FHSCST."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import paired_fhscst as trial, am_context as am
from snr_benchmark import frozen_context as frozen, nested_context as ctx

OUT = Path("experiments/paired_fhscst_controls26_20db")


def direct_scores(w):
    return torch.stack([am.score(w,False),ctx.tone_evidence(w)],1)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads((trial.OUT/"metrics.json").read_text())
    selected=spec["selected"]
    blocks=int(selected.split("_")[0])
    evaluate,bases=ctx.frozen_short(),frozen.notch_harmonic.bank()
    controls=None
    report={"selected":selected,"results":{}}
    for split in ("val","test",*trial.BLIND):
        x,y=trial.records(split)
        if split in ("val","test"):
            with np.load(frozen.midpoint.OUT/f"{split}.npz") as data:
                np.testing.assert_array_equal(y,data["y_true"])
                old=data["y_pred"]
        else:
            old=frozen.predict(np.ascontiguousarray(x[:,:4*ctx.N]),evaluate,bases)
        w=torch.from_numpy(x[:,ctx.N:blocks*ctx.N])
        scored=torch.cat([trial.row_scores(v.cuda()) for v in w.split(64)]).cpu().numpy()
        direct=torch.cat([direct_scores(v.cuda()) for v in w.split(48)]).cpu().numpy()
        assert np.isfinite(scored).all() and np.isfinite(direct).all()
        # Shift the existing likelihood scale so that the common validation
        # grid corresponds to log likelihood thresholds -4 through 12.
        pred,c=trial.classify(old,y,direct+8,controls)
        if split=="val":
            controls=c
            report["direct_cuts"]=c
        predictions={"direct":pred,"original_0.8":old}
        for j,mode in enumerate(trial.MODES):
            key=f"{blocks}_{mode}"
            predictions[mode],_=trial.classify(old,y,scored[:,j],spec["cuts"][key])
        chosen=predictions["paired_complex"]
        assert int(sum(chosen==y))==spec["results"][str(split)][selected]
        report["results"][str(split)]={name:dict(correct=int(sum(p==y)),n=len(y),
            gained_by_fhscst=int(sum((chosen==y)&(p!=y))),lost_by_fhscst=int(sum((chosen!=y)&(p==y))))
            for name,p in predictions.items()}
        np.savez_compressed(OUT/f"{split}.npz",y_true=y,**predictions)
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(split,report["results"][str(split)]["direct"],flush=True)


if __name__=="__main__":
    main()
