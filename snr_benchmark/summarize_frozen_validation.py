from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"experiments"
SOURCE=ROOT/"frozen_upstream_snr26"
SNR=ROOT/"frozen_26_cross_snr"

def write(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main():
    SNR.mkdir(exist_ok=True)
    metrics=json.loads((SOURCE/"metrics.json").read_text())
    rows=[]
    hashes={}
    for split in ["test","9448701","9448702","9448703"]:
        with np.load(SOURCE/f"{split}_full.npz") as ref:
            labels,full=ref["y_true"],ref["y_pred"]
        for arm in ("no_physical_heads","no_context","no_fhscst"):
            with np.load(SOURCE/f"{split}_{arm}.npz") as other:
                np.testing.assert_array_equal(labels,other["y_true"])
                pred=other["y_pred"]
            for k in range(26):
                part=labels==k
                rows.append(dict(split=split,arm=arm,label=k,n=int(part.sum()),
                    full_correct=int((full[part]==k).sum()),ablated_correct=int((pred[part]==k).sum()),
                    corrected_by_full=int(((full[part]==k)&(pred[part]!=k)).sum()),
                    regressed_by_full=int(((full[part]!=k)&(pred[part]==k)).sum())))
    write(SOURCE/"paired_classes.csv",rows)
    rows=[]
    with np.load(SOURCE/'test_full.npz') as baseline:
        official_labels=baseline['y_true']
    for split in ("test","30dB","40dB","clean"):
        name=split if split!="test" else "20dB"
        with np.load(SOURCE/f"{split}_full.npz") as saved:
            np.testing.assert_array_equal(official_labels,saved["y_true"])
            y,p=saved["y_true"],saved["y_pred"]
        m=np.bincount(y*26+p,minlength=676).reshape(26,26)
        for i,j in zip(*np.nonzero(m)):
            rows.append(dict(condition=name,true_class=i,predicted_class=j,n=m[i,j]))
        assert int(m.trace())==metrics[f"{split}_full"]["correct"]
    write(SNR/"confusions.csv",rows)
    for p in sorted(SOURCE.glob("*.npz")):
        with np.load(p) as z:
            hashes[p.stem]=hashlib.sha256(z["y_pred"].astype("<i8").tobytes()).hexdigest()
    (SOURCE/"prediction_hashes.json").write_text(json.dumps(hashes,indent=2))
    (SNR/"metrics.json").write_text(json.dumps({("20dB" if k=="test" else k):{
        field:metrics[k+"_full"][field] for field in ("correct","n","macro_f1")} for k in ("test","30dB","40dB","clean")},indent=2))

if __name__=="__main__":
    main()

