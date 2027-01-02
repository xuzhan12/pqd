"""Post hoc validation-only calibration diagnostic. Does not modify the classifier."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from . import supplement_signal as s

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/snr10_calibration26"
PRIOR = ROOT / "experiments/snr10_26"


@torch.no_grad()
def main():
    torch.manual_seed(42)
    x,e,valid,_ = s.data('val')
    wave=x+e*10**0.5
    rows=[]
    meta=dict(validation_waveforms=s.sha256(wave),validation_labels=s.sha256(valid),
              validation_noise=[42,1,200],scale=10**0.5,quantile=0.99,
              method="higher",test_scores={},operator=">")
    for blocks in (4,12):
        w=torch.tensor(wave[:,1280:blocks*1280],device="cuda")
        v=np.concatenate([s.transform(z) for z in w.split(16)])
        assert np.isfinite(v).all()
        neg=np.isin(valid,[0,4])
        assert neg.sum()==600
        # No selection among methods or settings based on test results.
        def score(a,j,task):
            return a[:,j,0] if task=="AM" else a[:,j,1:].max(1)
        tasks={"AM":[5,15],"tone":[9,16]}
        cuts={(j,t):float(np.quantile(score(v,j,t)[neg],.99,method="higher"))
              for j in range(len(s.METHODS)) for t in tasks}
        with np.load(PRIOR/f"signal_test_10_{blocks}.npz") as test:
            u,y=test["scores"],test["labels"]
        meta["test_scores"][blocks]=s.sha256(u)
        for j,method in enumerate(s.METHODS):
            for task,labels in tasks.items():
                p=score(u,j,task)
                pos=p[np.isin(y,labels)]
                null=p[np.isin(y,[0,4])]
                assert len(pos)==len(null)==600
                cut=cuts[j,task]
                tp,fp=int((pos>cut).sum()),int((null>cut).sum())
                diff=pos[:,None]-null
                auc=float((diff>0).mean()+.5*(diff==0).mean())
                rows.append(dict(seconds=blocks/5,target=task,method=method,threshold=cut,
                    TP=tp,FP=fp,TPR_pct=round(tp/6,4),FPR_pct=round(fp/6,4),AUC=round(auc,6)))
                if method=="Proposed":
                    print(rows[-1],flush=True)
    (OUT/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n")
    with (OUT/"validation_calibration.csv").open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()