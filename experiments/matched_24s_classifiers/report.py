"""Recompute every reported score from saved, paired predictions and render the figure."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).parent
MODELS={"lda":"收缩 LDA","svm":"RBF-SVM","forest":"随机森林","bigru":"BiGRU",
        "transformer":"Transformer","dscnn":"2D-DSCNN","dual_repvgg":"双频 RepVGG","full":"本文完整系统"}
FRESH=("9448701","9448702","9448703")
NAMES=("正常","暂降","暂升","中断","谐波","调幅","振荡暂态","脉冲暂态","周期缺口","间谐波",
       "暂降＋谐波","暂升＋调幅","中断＋脉冲","暂降＋振荡","暂升＋缺口","谐波＋调幅","谐波＋间谐波",
       "调幅＋缺口","暂降＋谐波＋调幅","暂升＋谐波＋振荡","中断＋调幅＋脉冲","暂降＋缺口＋间谐波",
       "谐波＋调幅＋缺口","暂降＋谐波＋调幅＋振荡","暂升＋谐波＋缺口＋间谐波","中断＋谐波＋调幅＋脉冲")

def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)

def run(project,cache):
    labels,full={},{}
    for split in ("test",*FRESH):
        with np.load(cache/f"{split}.npz") as data:
            labels[split]=data["labels"]
        with np.load(project/"experiments/frozen_fractional26_20db"/f"{split}.npz") as z:
            np.testing.assert_array_equal(labels[split],z["y_true"])
            full[split]=z["y_pred"]
    rows,counts,hashes=[],[],{}
    recalls=[]
    for name in MODELS:
        if name=="full": pred=full
        else:
            with np.load(OUT/(name+"_predictions.npz")) as z:
                pred={k:z[k] for k in labels}
            metrics=json.loads((OUT/(name+".json")).read_text())
        hashes[name]={}
        for split in ("test",*FRESH,"pooled"):
            keys=FRESH if split=="pooled" else (split,)
            y=np.concatenate([labels[k] for k in keys])
            p=np.concatenate([pred[k] for k in keys])
            f=np.concatenate([full[k] for k in keys])
            assert p.shape==y.shape and p.min()>=0 and p.max()<26
            hashes[name][split]=hashlib.sha256(p.astype("<i8").tobytes()).hexdigest()
            m=np.bincount(26*y+p,minlength=676).reshape(26,26)
            ok=int(m.trace()); macro=float(np.mean(2*m.diagonal()/(m.sum(0)+m.sum(1))))
            gains=int(((f==y)&(p!=y)).sum()); losses=int(((f!=y)&(p==y)).sum())
            if split!="pooled" and name!="full":
                z=metrics["results"][split]
                assert (ok,gains,losses)==(z["correct"],z["full_gains"],z["full_losses"])
                assert np.isclose(macro,z["macro_f1"])
            rows.append(dict(model=name,split=split,n=len(y),correct=ok,accuracy=ok/len(y),macro_f1=macro,
                             full_gains=gains,full_losses=losses))
            for i in range(26):
                counts.append(dict(model=name,split=split,class_id=i,n=m.sum(1)[i],correct=m[i,i],
                             full_gains=int(((y==i)&(f==y)&(p!=y)).sum()),full_losses=int(((y==i)&(f!=y)&(p==y)).sum())))
            if split=="pooled":recalls.append(100*m.diagonal()/m.sum(1))
    write("comparison.csv",rows);write("paired_classes.csv",counts)
    (OUT/"prediction_hashes.json").write_text(json.dumps(hashes,indent=2))
    recalls=np.asarray(recalls)
    chosen=np.argsort(recalls[:-1].mean(0),kind="stable")[:6]
    mat=recalls[:,chosen]
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],"font.size":8})
    f,ax=plt.subplots(figsize=(6.2,3.45))
    ax.imshow(mat,aspect="auto",cmap="Blues",vmin=0,vmax=100)
    ax.set_xticks(range(len(chosen)),[NAMES[i].replace("＋","\n＋") for i in chosen])
    ax.set_yticks(range(len(MODELS)),list(MODELS.values()))
    for i,j in np.ndindex(mat.shape):
        ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",color="white" if mat[i,j]>65 else "#153049")
    ax.tick_params(length=0,pad=4)
    f.subplots_adjust(left=.22,right=.99,top=.98,bottom=.25)
    f.savefig(OUT/"class_recall.png",dpi=300)
    print("lowest mean recall classes:",[(int(i),NAMES[i]) for i in chosen])
    print([r for r in rows if r["split"] in ("test","pooled")])
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--project",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    args=ap.parse_args();run(args.project,args.cache)
