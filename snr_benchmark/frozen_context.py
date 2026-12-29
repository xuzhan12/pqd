"""Replay the frozen 20 dB configuration from 0.8 s waveforms without labels."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import am_context as am, joint_context as joint, midpoint
from snr_benchmark import nested_context as ctx, notch_harmonic, onset_bank, step_am, weighted_am

OUT = Path("experiments/frozen_context26_20db")
# Fixed before blind inference, independent of previous data and search seeds.
AUDIT_SEEDS = (4301801, 4301802, 4301803)


@torch.no_grad()
def predict(x, evaluate, bases):
    short = np.ascontiguousarray(x[:,:ctx.N])
    z = evaluate(short)
    def scores(idx, array, func, size=24):
        return torch.cat([func(w.cuda()) for w in torch.from_numpy(array[idx]).split(size)]).cpu().numpy()
    all_rows = np.arange(len(x))
    tags = torch.tensor([9 in r for r in ctx.RECIPES],device="cuda")
    extra = scores(all_rows,x[:,ctx.N:],ctx.tone_evidence,256)
    z += 2*torch.from_numpy(extra).cuda()[:,None]*tags
    logits = z.cpu().numpy()
    pred = logits.argmax(1)
    def select(*labels):
        return np.flatnonzero(np.isin(pred,labels))
    def decide(a,b,fn,cut,array):
        ix = select(a,b)
        if len(ix):
            pred[ix] = np.where(scores(ix,array,fn)>cut,b,a)
    for (a,b),alpha in zip(((2,11),(10,18),(12,20)),(.75,1.,.9)):
        ix = select(a,b)
        if len(ix):
            ll = scores(ix,short,lambda w:step_am.evidence(w,ctx.RECIPES[a]))
            pred[ix] = np.where((1-alpha)*(logits[ix,b]-logits[ix,a])+alpha*ll>0,b,a)
    for a,b,cut in [(0,6,0.),(1,13,-.5),(18,23,.5)]:
        decide(a,b,lambda w:onset_bank.evidence(w,a!=0),cut,short)
    for a,b,cut in [(0,9,0.),(4,16,1.)]:
        decide(a,b,ctx.tone_evidence,cut,x)
    for (a,b),cut in zip(am.PAIRS,(-.5,0.,0.,-.5,-.5,.5)):
        decide(a,b,lambda w:am.score(w,a in (2,10,12)),cut,x)
    for labels,offsets in [((0,5,9,6),(0,.5,0,0)),((4,15,16),(0,-1,-1))]:
        ix = select(*labels)
        if len(ix):
            ll = scores(ix,x,lambda w:joint.classify(labels[0],w))
            pred[ix] = np.array(labels)[(ll+np.array(offsets)).argmax(1)]
    for a,b,cut in [(2,11,0.),(10,18,-.5),(12,20,-.5)]:
        decide(a,b,lambda w:weighted_am.evidence(w,a==12),cut,x)
    ix = select(8,17,22)
    if len(ix):
        h = scores(ix,short,lambda w:notch_harmonic.score(w,bases))
        ll = scores(ix,x,lambda w:am.score(w,False))
        pred[ix] = np.where(h>12,22,np.where(ll>0,17,8))
    for a,b,cut in [(1,13,0.),(18,23,.5)]:
        decide(a,b,midpoint.evidence,cut,short)
    return pred


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    evaluate,bases = ctx.frozen_short(),notch_harmonic.bank()
    report = {"device":torch.cuda.get_device_name(),"audit_seeds":AUDIT_SEEDS,"results":{}}
    for name in ("test",*AUDIT_SEEDS):
        if name=="test":
            x,y = ctx.records("test")
        else:
            ctx.AUDIT_SEED = name
            x,y = ctx.records("fresh")
        pred = predict(x,evaluate,bases)
        if name=="test":
            with np.load(midpoint.OUT/"test.npz") as ref:
                np.testing.assert_array_equal(y,ref["y_true"])
                np.testing.assert_array_equal(pred,ref["y_pred"])
        report["results"][name] = dict(correct=int(sum(pred==y)),n=len(y))
        np.savez_compressed(OUT/f"{name}.npz",y_true=y,y_pred=pred)
        print(name,report["results"][name],flush=True)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
