"""Check the full input SNR and recompute confusion metrics from predictions."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from .data import sha256

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/snr10_26"
os.chdir(os.environ["PQD_ROOT"])
from . import frozen_upstream_snr as run


def main():
    results=json.loads((OUT/"classification.json").read_text())
    audit={}
    clean,y=run.condition(None)
    for db in (10,20):
        row=results[str(db)]
        x,labels=run.condition(db)
        np.testing.assert_array_equal(labels,y)
        assert sha256(x)==row['waveforms']
        signal=noise=0.
        for a,b in zip(np.array_split(clean,60),np.array_split(x,60)):
            signal+=np.square(a,dtype=np.float64).sum()
            noise+=np.square(b.astype(np.float64)-a).sum()
        realized=float(10*np.log10(signal/noise))
        assert abs(realized-db)<.01
        del x
        with np.load(OUT/f"class_{db}.npz") as p:
            np.testing.assert_array_equal(y,p["y"])
            for k,metrics in row["stages"].items():
                pred=p[k]
                f1=[]
                for j in range(26):
                    tp=np.sum((pred==j)&(y==j))
                    f1.append(2*tp/((pred==j).sum()+(y==j).sum()))
                assert metrics["correct"]==np.sum(pred==y)
                assert abs(np.mean(f1)-metrics["macro_f1"])<1.e-12
                assert sha256(pred)==metrics["predictions"]
            pred=p["final"]
            mid=p["middle"]
            candidates=np.unique(run.fh.AM_PAIRS+run.fh.TONE_PAIRS)
            audit[str(db)]=dict(realized_db=realized,middle_candidates=int(np.isin(mid,candidates).sum()),
                long_changes=int((mid!=p["long"]).sum()),wrong=int((pred!=y).sum()),
                normal_as_impulse=int(((y==0)&(pred==7)).sum()),
                predicted_classes=np.bincount(pred,minlength=26).tolist())
        print(db,audit[str(db)],flush=True)
    with (OUT/"detection.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==48
    for blocks in (4,12):
        for db in (10,20):
            with np.load(OUT/f"signal_test_{db}_{blocks}.npz") as score:
                yy=score["labels"]
                for task,positive in [("AM",[5,15]),("tone",[9,16])]:
                    v=score["scores"][:,-1,:]
                    stat=v[:,0] if task=="AM" else v[:,1:].max(1)
                    row,=[r for r in rows if int(r["dB"])==db and float(r["seconds"])==blocks/5
                          and r["method"]=="Proposed" and r["target"]==task]
                    hit=stat>float(row["threshold"])
                    assert hit[np.isin(yy,positive)].sum()==int(row["TP"])
                    assert hit[np.isin(yy,[0,4])].sum()==int(row["FP"])
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()