"""Reproduce S2, then scale the same test noise to 10 dB. No recalibration."""
import csv
from pathlib import Path
import numpy as np
import torch
from . import supplement_signal as s

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/snr10_26"
REF = ROOT / "experiments/supplement26"


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    torch.manual_seed(42)
    checks={(r['split'],int(r['db'])):(r['wave'],r['labels'])
            for r in read(REF/'sources.csv') if r['db']=='20'}
    control={(float(r["s"]),r["target"],r["method"]):(int(r["TP"]),int(r["FP"]))
            for r in read(REF/'S2_summary.csv') if r['dB']=='20'}
    cuts={}
    rows=[]
    sources=[]
    for split in ('val','test'):
        x,e,y,ids=s.data(split)
        for db in ([20] if split=='val' else [20,10]):
            wave=x+e*10**((20-db)/20)
            pair=s.sha256(wave),s.sha256(y)
            if db==20:
                assert pair==checks[split,db]
            sources.append(dict(split=split,db=db,wave=pair[0],labels=pair[1]))
            for blocks in (4,12):
                w=torch.tensor(wave[:,1280:blocks*1280],device='cuda')
                scores=np.concatenate([s.transform(v) for v in w.split(16)])
                assert np.isfinite(scores).all()
                np.savez_compressed(OUT/f"signal_{split}_{db}_{blocks}.npz",scores=scores,labels=y,ids=ids)
                neg=np.isin(y,[0,4])
                for j,method in enumerate(s.METHODS):
                    for target,labels in [('AM',[5,15]),('tone',[9,16])]:
                        score=scores[:,j,0] if target=='AM' else scores[:,j,1:].max(1)
                        key=blocks,j,target
                        if split=='val':
                            cuts[key]=float(np.quantile(score[neg],.99,method='higher'))
                            continue
                        pos=np.isin(y,labels)
                        assert pos.sum()==neg.sum()==600
                        yes=score>cuts[key]
                        tp,fp=int(yes[pos].sum()),int(yes[neg].sum())
                        if db==20:
                            assert (tp,fp)==control[blocks/5,target,method],(method,tp,fp)
                        if method=="Proposed":
                            print(db,blocks/5,target,tp,fp,flush=True)
                        rows.append(dict(dB=db,seconds=blocks/5,target=target,method=method,
                            threshold=cuts[key],positive=600,negative=600,TP=tp,FP=fp,
                            TPR_pct=round(tp/6,4),FPR_pct=round(fp/6,4)))
                print("Completed",split,db,blocks,flush=True)
                if rows:
                    write("detection.csv",rows)
            write('sources.csv',sources)


if __name__=="__main__":
    main()