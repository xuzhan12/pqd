"""Paired steady-state comparisons. Run from the repository with -m."""
import csv
import math
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from .supplement_base import OUT, fh, sha256, DEFAULT_DATA_DIR
from .data import load_split

FS=6400
TONE=np.array([175,225,275,325])
METHODS=['STFT','Morlet','ST','FHSCST_scaled','Residual_Hann','Proposed']
def data(split):
    i={'val':1,'test':2}[split]
    rng=np.random.default_rng(np.random.SeedSequence(42).spawn(3)[i])
    y=rng.permutation(np.repeat(np.arange(26),300))
    t=np.arange(15360)/FS
    x=np.stack([fh.ctx.waveform(fh.ctx.RECIPES[k],rng,t) for k in y])
    ref,labels=load_split(DEFAULT_DATA_DIR,split)
    np.testing.assert_array_equal(y,labels)
    np.testing.assert_array_equal(x[:,:1280],ref)
    ids=np.where(np.isin(y,[0,4,5,15,9,16]))[0]
    seed=np.random.SeedSequence([42,i,200])
    noise=[]
    for j,s in enumerate([seed,*seed.spawn(11)]):
        a=x[:,1280*j:1280*(j+1)]
        noise.append((fh.ctx.add_noise(a,20,np.random.default_rng(s))[ids]-a[ids]))
    return x[ids],np.hstack(noise),y[ids],ids

@lru_cache(None)
def kernels(n,display):
    df=FS/n
    side=torch.arange(math.ceil(5/df),math.floor(20/df)+1,device='cuda')
    mid=round(50/df)
    bins=torch.cat([mid-side,mid+side,torch.tensor(TONE,device='cuda')/df]).round().long()
    if display:
        bins=torch.arange(round(20/df),round(350/df)+1,device='cuda')
    hz=bins*df
    f=torch.fft.fftfreq(n,1/FS,device='cuda')
    def hann(length,double):
        w=torch.fft.fft(torch.hann_window(length,device='cuda'),n=n)
        w=w.square() if double else w
        return torch.fft.fft(torch.fft.ifft(w).real.roll(-length if double else -length//2)).real/w[0].real
    ratio=f[None,:]/hz[:,None]
    return bins,hz,[hann(1280,False),torch.exp(-18*ratio.square())*(ratio>-1),
        torch.exp(-2*math.pi**2*ratio.square()),
        torch.where(((hz>=130)&(hz<=400))[:,None],hann(320,True),hann(130,True)),hann(640,True)]

def transform(x,display=False):
    n=x.shape[1]
    bins,hz,windows=kernels(n,display)
    spec=torch.fft.fft(x)
    power=spec[:,:n//2+1].abs()[:,None]
    for _ in range(5):
        power=F.avg_pool1d(power,5,1,2)
    a=power[:,0]
    peaks=(a>.007*a.amax(1,keepdim=True))&(a>a.roll(1,1))&(a>a.roll(-1,1))
    # Six fixed analysis rows for the residual. Display extra rows as missing.
    idx=(bins[:,None]+torch.arange(n,device='cuda'))%n
    shifted=spec[:,idx]
    frames=n//320
    result=[]
    for j,window in enumerate(windows):
        if j==4:
            shifted=torch.fft.fft(fh.synchronous_residual(x))[:,idx]
        # Folding the spectrum gives the exact inverse FFT at 320-point hops.
        coeff=torch.fft.ifft((shifted*window).reshape(len(x),len(bins),320,frames).mean(2)).abs()*2
        coeff=coeff[:,:,2:-1]
        if j==3:
            coeff=coeff.masked_fill(~peaks[:,bins,None],torch.nan if display else 0)
        if display:
            if j==4:
                keep=torch.isin(bins,torch.tensor([40,60,175,225,275,325],device='cuda').mul(n).div(FS).round().long())
                coeff=coeff.masked_fill(~keep[None,:,None],torch.nan)
            result.append(coeff.cpu().numpy())
        elif j!=4:
            score=coeff.mean(-1)
            left,right=score[:,:-4].chunk(2,dim=1)
            am=((left.square()+right.square())/2).sqrt().amax(1)
            result.append(torch.cat([am[:,None],score[:,-4:]],1))
    if display:
        return hz.cpu().numpy(),np.stack(result)
    scores,tones=fh.row_scores(x,return_tone_rows=True)
    for mode in (1,2):
        result.append(torch.cat([scores[:,mode,:1],tones],1))
    return torch.stack(result,1).cpu().numpy()

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def s1():
    x,e,y,ids=data('test')
    pick=[np.where(y==k)[0][0] for k in [0,5,9,15,16]]
    for blocks in [4,12]:
        w=torch.tensor((x+e)[pick,1280:blocks*1280],device='cuda')
        a=[transform(v[None],True) for v in w]
        np.savez_compressed(OUT/f'S1_{blocks}.npz',hz=a[0][0],maps=np.concatenate([v[1] for v in a],axis=1),
                            labels=y[pick],ids=ids[pick],wave=w.cpu().numpy())
        probe=torch.sin(2*torch.pi*175*torch.arange(w.shape[1],device='cuda')/FS)
        vals=transform(probe[None])[0,:4,1]
        print('175 Hz amplitude',vals,flush=True)
        assert np.allclose(vals,1,atol=.001)
    print('S1 done',flush=True)

def s2():
    cuts={}
    rows=[]
    sources=[]
    for split in ['val','test']:
        x,e,y,ids=data(split)
        truth=TONE[np.abs(np.fft.rfft(x[:,:1280]))[:,TONE//5].argmax(1)]
        for db in ([20] if split=='val' else [20,30,40,0]):
            wave=x+e*10**((20-db)/20) if db else x
            sources.append(dict(split=split,db=db or 'clean',wave=sha256(wave),labels=sha256(y)))
            for blocks in (4,12):
                w=torch.tensor(wave[:,1280:blocks*1280],device='cuda')
                scores=np.concatenate([transform(v) for v in w.split(16)])
                assert np.isfinite(scores).all()
                np.savez_compressed(OUT/f'S2_{split}_{db}_{blocks}.npz',scores=scores,labels=y,ids=ids,tone=truth)
                for j,method in enumerate(METHODS):
                    for target,labels in [('AM',[5,15]),('tone',[9,16])]:
                        tone=scores[:,j,1:]
                        score=scores[:,j,0] if target=='AM' else tone.max(1)
                        key=(blocks,j,target)
                        if split=='val':
                            cuts[key]=float(np.quantile(score[np.isin(y,[0,4])],.99,method='higher'))
                        cut=cuts[key]
                        for bg in [0,1]:
                            for freq in ([0] if target=='AM' else [0,*TONE]):
                                pos=y==labels[bg]
                                neg=y==[0,4][bg]
                                yes=score>cut
                                if freq:
                                    pos &= truth==freq
                                fp=(tone[:,list(TONE).index(freq)]>cut) if freq else yes
                                located=(TONE[tone.argmax(1)]==truth)&yes&pos
                                rows.append(dict(split=split,db=db or 'clean',seconds=blocks/5,method=method,target=target,
                                    harmonic=bg,freq=freq,threshold=cut,positive=pos.sum(),negative=neg.sum(),
                                    tp=(yes&pos).sum(),fp=(fp&neg).sum(),located=located.sum() if target=='tone' else ''))
                print(split,db,blocks,flush=True)
    write('S2.csv',rows)
    write('sources.csv',sources)
if __name__=='__main__':
    s1()
    s2()
