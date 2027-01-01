"""Matched 2.4-s benchmark. Inputs are derived only from observed voltage."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.generate_ieee1159_26 import FS,N,RECIPES,waveform
from snr_benchmark.data import noisy_split,add_noise

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments"/"matched_24s_classifiers"
OUT.mkdir(exist_ok=True)
FRESH=(9448701,9448702,9448703)
# Bands are shared across all classifiers. Narrow bands cover AM and interharmonics.
EDGES=(0,20,29,35,40,45,49,52,55,60,65,71,90,130,160,170,181,210,220,231,240,
       260,270,281,305,320,331,375,450,550,700,900,1200,1600,2200,3201)
LOW=EDGES.index(130)
MODELS=("lda","svm","forest","bigru","transformer","dscnn","dual_repvgg")

def features(w):
    chunks=[]
    for part in (w[:,:N].reshape(len(w),10,128),w[:,N:].reshape(len(w),11,N),w[:,None,N:]):
        length=part.shape[-1]
        size=max(2048,length)
        taper=torch.hann_window(length,device=w.device)
        spectrum=2*torch.fft.rfft(part*taper,n=size).abs()/taper.sum()
        freq=torch.arange(spectrum.shape[-1],device=w.device)*FS/size
        cols=[spectrum[:,:,(freq>=lo)&(freq<hi)].amax(-1) for lo,hi in zip(EDGES,EDGES[1:])]
        diff=part.diff(dim=-1)
        cols.extend([part.square().mean(-1).sqrt(),part.abs().amax(-1),
                     diff.abs().amax(-1),diff.square().mean(-1).sqrt()])
        chunks.append(torch.stack(cols,1))
    return torch.cat(chunks,-1).clamp_min(1e-7).log().cpu().numpy()

def prepare(split,root):
    official=isinstance(split,str)
    if official:
        index=("train","val","test").index(split)
        latent=np.random.SeedSequence(42).spawn(3)[index]
        seed=np.random.SeedSequence([42,index,200])
    else:
        latent,seed=np.random.SeedSequence(split).spawn(2)
    rng=np.random.default_rng(latent)
    noises=[np.random.default_rng(s) for s in [seed,*seed.spawn(11)]]
    y=rng.permutation(np.repeat(np.arange(26),900 if split=="train" else 300)).astype(np.int64)
    t=np.arange(12*N)/FS
    if official:
        ref,labels=noisy_split(root/"data/ieee1159_26_seed42",split,"20dB",42)
        np.testing.assert_array_equal(y,labels)
    digest=hashlib.sha256()
    parts=[]
    for i in range(0,len(y),48):
        x=np.stack([waveform(RECIPES[k],rng,t) for k in y[i:i+48]])
        for j,g in enumerate(noises):
            block=x[:,j*N:(j+1)*N]
            block[:]=add_noise(block,20,g)
        if official:
            np.testing.assert_array_equal(ref[i:i+len(x)],x[:,:N])
        digest.update(x.tobytes())
        parts.append(features(torch.from_numpy(x).cuda()))
    print("features",split,len(y),flush=True)
    return np.concatenate(parts),y,digest.hexdigest()

def summaries(x):
    # Ordered early/late frames plus global tail. Collapse phase/start variation.
    early=x[:,:,:10]
    late=x[:,:,10:21]
    return np.concatenate([early.min(2),early.max(2),early.mean(2),early.std(2),
                           late.mean(2),late.std(2),x[:,:,-1]],1)

class SplitRows(nn.Module):
    channels=(LOW,len(EDGES)-1+4-LOW)
    def forward(self,x):
        return x[:,:LOW],x[:,LOW:]

class GRU(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.gru=nn.GRU(channels,48,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(192,96),nn.ReLU(),nn.Dropout(.2),nn.Linear(96,26))
    def forward(self,x):
        seq,_=self.gru(x.transpose(1,2).contiguous())
        return self.head(torch.cat([seq.amax(1),seq.mean(1)],1))

class TemporalTransformer(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.proj=nn.Linear(channels,48)
        self.positions=nn.Parameter(torch.randn(1,22,48)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
            48,4,dim_feedforward=96,dropout=.1,batch_first=True),num_layers=2)
        self.head=nn.Linear(96,26)
    def forward(self,x):
        z=self.encoder(self.proj(x.transpose(1,2))+self.positions)
        return self.head(torch.cat([z.mean(1),z.amax(1)],1))

class SpectralCNN(nn.Module):
    def __init__(self):
        super().__init__()
        from models.dscnn2d import DSCNN2D
        base=DSCNN2D(26)
        self.features,self.proj,self.cls=base.features,base.proj,base.cls
    def forward(self,x):
        z=self.features(x[:,None])
        return self.cls(self.proj(torch.cat([z.mean((2,3)),z.amax((2,3))],1)))

def train_net(name,x,y):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_float32_matmul_precision("high")
    from models.dual_repvgg import DualBranchRepVGGSpectral
    if name=="bigru": model=GRU(x["train"].shape[1])
    elif name=="transformer": model=TemporalTransformer(x["train"].shape[1])
    elif name=="dscnn": model=SpectralCNN()
    else: model=DualBranchRepVGGSpectral(feat_dim=192,n_classes=26,high_auxiliary=False,
                                         frontend=SplitRows(),pool_size=1)
    model=model.cuda()
    tensors={k:torch.from_numpy(v).cuda() for k,v in x.items()}
    labels=torch.from_numpy(y["train"]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0003)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3)
    @torch.no_grad()
    def predict(k):
        model.eval()
        out=[]
        for v in tensors[k].split(256):
            z=model(v)
            out.append((z["logits"] if isinstance(z,dict) else z).argmax(1).cpu().numpy())
        return np.concatenate(out)
    best=-1
    history=[]
    for epoch in range(1,41):
        model.train()
        for ix in torch.randperm(len(labels),device="cuda").split(256):
            z=model(tensors["train"][ix])
            if isinstance(z,dict):
                loss=F.cross_entropy(z["logits"],labels[ix])+.25*F.cross_entropy(z["low_logits"],labels[ix])
            else:loss=F.cross_entropy(z,labels[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val=int((predict("val")==y["val"]).sum())
        history.append(val)
        scheduler.step(-val)
        if val>best:
            best,best_epoch=val,epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch%5==0: print(name,epoch,best,flush=True)
        if epoch-best_epoch>=9:break
    model.load_state_dict(state)
    torch.save(state,OUT/(name+".pt"))
    return {k:predict(k) for k in x if k!="train"},dict(best_epoch=best_epoch,validation_correct=history)

def classical(name,x,y):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits
    inputs={k:summaries(v) for k,v in x.items()}
    scaler=StandardScaler().fit(inputs["train"])
    inputs={k:scaler.transform(v) for k,v in inputs.items()}
    if name=="lda":
        models=[LinearDiscriminantAnalysis(solver="lsqr",shrinkage=v) for v in (.01,.1)]
    elif name=="forest":
        models=[RandomForestClassifier(n_estimators=180,min_samples_leaf=v,random_state=42,n_jobs=4) for v in (1,3)]
    else:
        models=[SVC(C=v,gamma="scale",cache_size=320) for v in (2,8)]
    best=-1; counts=[]
    with threadpool_limits(limits=3):
        for m in models:
            m.fit(inputs["train"],y["train"])
            correct=int((m.predict(inputs["val"])==y["val"]).sum());counts.append(correct)
            if correct>best: best,selected=correct,m
        preds={k:selected.predict(v) for k,v in inputs.items() if k!="train"}
    import joblib
    joblib.dump((scaler,selected),OUT/(name+".joblib"))
    return preds,dict(chosen=selected.get_params(),validation_correct=counts)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--models",nargs="+",choices=MODELS)
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    x,y,hashes={},{},{}
    for split in ("train","val","test",*FRESH):
        cache=args.cache/f"{split}.npz"
        if not cache.exists():
            a,b,digest=prepare(split,args.project)
            np.savez(cache,features=a,labels=b,digest=digest)
        with np.load(cache) as saved:
            x[split],y[split],hashes[str(split)]=saved["features"],saved["labels"],str(saved["digest"])
    if not args.models:return
    mu=x["train"].mean(axis=(0,2),dtype=np.float64).astype(np.float32)[None,:,None]
    sd=x["train"].std(axis=(0,2),dtype=np.float64).astype(np.float32)[None,:,None].clip(.00001)
    np.savez(OUT/("normalization_"+args.models[0]+".npz"),mean=mu,std=sd)
    for a in x.values():
        a-=mu
        a/=sd
    full={}
    for k in ("test",*FRESH):
        with np.load(args.project/"experiments/frozen_fractional26_20db"/f"{k}.npz") as z:
            np.testing.assert_array_equal(y[k],z["y_true"])
            full[k]=z["y_pred"]
    for name in args.models:
        if name in ("lda","forest","svm"):pred,cfg=classical(name,x,y)
        else:pred,cfg=train_net(name,x,y)
        report={"configuration":cfg,"waveform_sha256":hashes,"results":{}}
        for k in ("val","test",*FRESH):
            z=pred[k]
            m=np.bincount(y[k]*26+z,minlength=676).reshape(26,26)
            row=dict(correct=int(m.trace()),n=len(z),macro_f1=float(np.mean(2*m.diagonal()/(m.sum(0)+m.sum(1)))))
            if k!="val":
                row.update(full_gains=int(((full[k]==y[k])&(z!=y[k])).sum()),full_losses=int(((full[k]!=y[k])&(z==y[k])).sum()))
            report["results"][str(k)]=row
        np.savez_compressed(OUT/f"{name}_predictions.npz",**{str(k):v for k,v in pred.items()})
        (OUT/f"{name}.json").write_text(json.dumps(report,indent=2))
        print("finished",name,report["results"]["test"],flush=True)
    import sklearn
    (OUT/("environment_"+args.models[0]+".json")).write_text(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),numpy=np.__version__,sklearn=sklearn.__version__,python=platform.python_version()),indent=2))

if __name__=="__main__":main()
