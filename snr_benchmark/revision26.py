"""Run from repository root with PQD_ROOT set to the archived checkpoint project."""
from snr_benchmark.supplement_base import ROOT, BASE, fh, final, sha256
from snr_benchmark import frozen_context as ctx, paired_fhscst_controls as ctr
import numpy as np
import torch, json, platform, math, hashlib
out=ROOT/'experiments/revision26'
out.mkdir(exist_ok=True)
spec=json.loads((fh.OUT/'metrics.json').read_text())
cuts=spec['cuts']['12_paired_complex']
last=json.loads((final.first.OUT/'metrics.json').read_text())['cuts']
notch=json.loads((final.notch.OUT/'metrics.json').read_text())['cut']
bank=final.notch.notch_harmonic.bank()
ev=fh.ctx.frozen_short()
result=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else {}
def save(k,v):
    result[k]=v
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print(k,str(v)[:160],flush=True)
def metrics(y,p):
    m=np.bincount(26*y+p,minlength=676).reshape(26,26)
    neg=np.isin(y,[i for i,r in enumerate(fh.ctx.RECIPES) if 5 not in r])
    return [int(sum(p==y)),round(float((2*m.diagonal()/(m.sum(0)+m.sum(1))).mean()),6),int(sum(neg & np.isin(p,np.unique(y[~neg])))),int(neg.sum())]
def paired(y,p,b):
    a=int(sum((p==y)&(b!=y)));c=int(sum((b==y)&(p!=y)))
    return [a,c, min(1,2*sum(math.comb(a+c,j) for j in range(min(a,c)+1))/2**(a+c))]
def feature(x):
    return torch.cat([fh.row_scores(w.cuda())[:,2] for w in torch.from_numpy(x[:,1280:]).split(64)]).cpu().numpy()
def finish(x,z):
    return final.finish(x,z,bank,last,notch)
def before(x,model):
    return ctx.predict(np.ascontiguousarray(x[:,:5120]),model,bank)
def review(a,f,c=cuts):
    return fh.classify(a,None,f,c)[0]
def probe(hz):
    # Paired synthetic records, only the fundamental and its phase-locked components change.
    seed,noise=np.random.SeedSequence(8312407).spawn(2)
    rng=np.random.default_rng(seed)
    y=rng.permutation(np.repeat(np.arange(26),60))
    t=np.arange(15360)/6400
    import data.generate_ieee1159_26 as gen
    try:
        gen.F0=hz
        x=np.stack([gen.waveform(gen.RECIPES[k],rng,t) for k in y])
    finally:
        gen.F0=50
    for j,s in enumerate([noise,*noise.spawn(11)]):
        b=x[:,1280*j:1280*(j+1)]
        b[:]=fh.ctx.add_noise(b,20,np.random.default_rng(s))
    return x,y
def align(x):
    w=x[:,1280:]
    z=np.fft.rfft(w.reshape(len(w),11,1280),axis=2)[:,:,10]
    df=np.unwrap(np.angle(z),axis=1)@np.arange(-5,6)/(110*2*np.pi*.2)
    u=np.arange(w.shape[1])
    x2=x.copy()
    for i,d in enumerate(df):
        x2[i,1280:]=np.interp((u-u.mean())*50/(50+d)+u.mean(),u,w[i])
    return x2,df
@torch.no_grad()
def run():
    save('environment',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(),seed=8312407,weights={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'best.pt',BASE.parent/'dscnn_bands/best.pt',fh.ctx.PHYS/'head.pt',fh.ctx.JOINT/'head.pt',fh.ctx.MATCH/'head.pt']}))
    for hz in [50,49.95,50.05,49.98,50.02]:
        if str(hz) in result: continue
        x,y=probe(hz)
        a=before(x,ev)
        b=review(a,feature(x))
        x2,d=align(x)
        t=review(a,feature(x2))
        p=finish(x,b)
        r=finish(x,t)
        save(str(hz),[metrics(y,p),metrics(y,r),round(float(np.abs(d+50-hz).mean()),6),paired(y,r,p),sha256(x)])
    other=fh.ctx.frozen_short(backbone='dscnn_bands')
    for split in ['val','test',*fh.BLIND]:
        if 'split'+str(split) in result: continue
        x,y=fh.records(split)
        z=np.load(ctr.OUT/f'{split}.npz')
        np.testing.assert_array_equal(z['y_true'],y)
        f=feature(x)
        a=z['original_0.8']
        b=review(a,f)
        np.testing.assert_array_equal(b,z['paired_complex'])
        p=finish(x,b)
        if split=='test':
            np.testing.assert_array_equal(p,np.load(final.OUT/'test.npz')['y_pred'])
        def updated(labels):
            changed=np.flatnonzero(labels!=b)
            v=p.copy()
            if len(changed):
                v[changed]=finish(x[changed],labels[changed])
            return v
        stats={'base':metrics(y,p),'sha':sha256(x)}
        for name in ['direct','paired_magnitude','peak_magnitude']:
            r=updated(z[name])
            stats[name]=[metrics(y,r),paired(y,r,p)]
        if split!='val':
            short=before(x,other)
            r=updated(review(short,f))
            stats['dscnn']=[metrics(y,r),paired(y,r,p)]
        stats['pairs']={}
        for axis,pairs in enumerate([fh.AM_PAIRS,fh.TONE_PAIRS]):
            for l,h in pairs:
                s=f[:,axis];cut=cuts[f'{l}_{h}']
                pos=y==h;neg=y==l
                stats['pairs'][f'{l}_{h}']=[cut,int(sum(pos)),int(sum(pos&(s>cut))),int(sum(neg&(s>cut))),[int(sum(pos&(s>cut*k))) for k in [.8,1.2]],[int(sum(neg&(s>cut*k))) for k in [.8,1.2]],paired(y[pos|neg],b[pos|neg],a[pos|neg])[:2],np.round(np.percentile(s[neg],[50,95]),2).tolist(),np.round(np.percentile(s[pos],[5,50]),2).tolist()]
        for k in [.8,1.2]:
            stats[str(k)]=metrics(y,updated(review(a,f,{n:v*k for n,v in cuts.items()})))
        save('split'+str(split),stats)
if __name__=='__main__':
    run()

