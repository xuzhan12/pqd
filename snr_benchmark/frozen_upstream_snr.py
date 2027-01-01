"""Frozen inference on matched-duration, 26-class data. Run from checkpoint project root."""
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import torch
from snr_benchmark import frozen_fractional as final, frozen_context as context
from snr_benchmark import nested_context as ctx, paired_fhscst as fh

OUT=Path(__file__).resolve().parents[1]/"experiments"/"frozen_upstream_snr26"
OUT.mkdir(parents=True,exist_ok=True)
CUTS=json.loads((final.first.OUT/"metrics.json").read_text())["cuts"]
NOTCH=json.loads((final.notch.OUT/"metrics.json").read_text())["cut"]
SPEC=json.loads((fh.OUT/"metrics.json").read_text())
assert SPEC["selected"]=="12_paired_complex"

def condition(db):
    rng=np.random.default_rng(np.random.SeedSequence(42).spawn(3)[2])
    y=rng.permutation(np.repeat(np.arange(26),300))
    t=np.arange(12*ctx.N)/ctx.FS
    x=np.stack([ctx.waveform(ctx.RECIPES[k],rng,t) for k in y])
    if db is not None:
        root=np.random.SeedSequence([42,2,db*10])
        for j,seed in enumerate([root,*root.spawn(11)]):
            block=x[:,j*ctx.N:(j+1)*ctx.N]
            block[:]=ctx.add_noise(block,db,np.random.default_rng(seed))
    ref,labels=ctx.noisy_split(ctx.DEFAULT_DATA_DIR,"test","clean" if db is None else f"{db}dB",42)
    np.testing.assert_array_equal(y,labels)
    np.testing.assert_array_equal(x[:,:ctx.N],ref)
    return x,y

def stage(x,ev,bases):
    short=ev(np.ascontiguousarray(x[:,:ctx.N]))
    prev=context.predict(np.ascontiguousarray(x[:,:4*ctx.N]),lambda _:short.clone(),bases)
    return short.argmax(1).cpu().numpy(),prev

def report(name,split,y,p,base):
    m=np.bincount(26*y+p,minlength=676).reshape(26,26)
    good=p==y
    row=dict(n=len(y),correct=int(good.sum()),macro_f1=float(np.mean(2*m.diagonal()/(m.sum(0)+m.sum(1)))),
             per_class_correct=m.diagonal().tolist(),gained=int((good&(base!=y)).sum()),lost=int((~good&(base==y)).sum()))
    result[f"{split}_{name}"]=row
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/f"{split}_{name}.npz",y_true=y,y_pred=p)
    print(split,name,row["correct"],row["n"],flush=True)

@torch.no_grad()
def main():
    bases=final.notch.notch_harmonic.bank()
    ev,off=ctx.frozen_short(),ctx.frozen_short(physical_heads=False)
    for split in ("test",*final.SEEDS,"30dB","40dB","clean"):
        if split in ("30dB","40dB","clean"):
            x,y=condition({"30dB":30,"40dB":40,"clean":None}[split])
            _,pred=final.predict(x,ev,bases,CUTS,NOTCH)
            report("full",split,y,pred,pred)
            continue
        x,y=fh.records(split)
        short,prev=stage(x,ev,bases)
        feature=torch.cat([fh.row_scores(v.cuda())[:,2] for v in torch.from_numpy(x[:,ctx.N:]).split(64)]).cpu().numpy()
        def review(labels):
            return fh.classify(labels,None,feature,SPEC["cuts"][SPEC["selected"]])[0]
        old=review(prev)
        with np.load(final.OUT/f"{split}.npz") as saved:
            np.testing.assert_array_equal(y,saved["y_true"])
            np.testing.assert_array_equal(old,saved["baseline"])
            full=final.finish(x,old,bases,CUTS,NOTCH)
            np.testing.assert_array_equal(full,saved["y_pred"])
        report("full",split,y,full,full)
        _,no_heads=stage(x,off,bases)
        for name,entrance in (("no_physical_heads",review(no_heads)),("no_context",review(short)),("no_fhscst",prev)):
            # Terminal rules depend only on the entrance label and same waveform.
            # All changed routes are freshly evaluated; unchanged routes reuse exact baseline outputs.
            changed=np.flatnonzero(old!=entrance)
            pred=full.copy()
            if len(changed):
                pred[changed]=final.finish(x[changed],entrance[changed],bases,CUTS,NOTCH)
            report(name,split,y,pred,full)
    paths=[ctx.BASE/"best.pt",ctx.PHYS/"head.pt",ctx.JOINT/"head.pt",ctx.MATCH/"head.pt",fh.OUT/"metrics.json",
           ctx.COHERENT/"metrics.json",final.first.OUT/"metrics.json",final.notch.OUT/"metrics.json",
           ctx.DEFAULT_DATA_DIR/"X_test.npy",ctx.DEFAULT_DATA_DIR/"y_test.npy"]
    meta=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
              python=platform.python_version(),numpy=np.__version__,seeds=list(final.SEEDS),
              hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/"environment.json").write_text(json.dumps(meta,indent=2))

if __name__=="__main__":
    result={}
    main()
