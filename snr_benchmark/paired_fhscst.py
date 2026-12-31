"""Compare sparse and phase-preserving Hann self-convolution S-transform rows."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snr_benchmark import frozen_context as frozen, nested_context as ctx
from snr_benchmark.data import load_split, DEFAULT_DATA_DIR

OUT = Path("experiments/paired_fhscst26_20db")
# All training/selection uses val. Blind seeds are fixed before evaluation.
BLIND = (7310401, 7310402, 7310403)
DURATIONS = (4, 8, 12)  # 0.8 s main protocol, separate extended-window experiments
MODES = ("peak_magnitude", "paired_magnitude", "paired_complex", "rectangular_complex")
AM_PAIRS = [(0,5),(4,15),(8,17),(2,11),(10,18),(12,20)]
TONE_PAIRS = [(0,9),(4,16)]


def records(split):
    if isinstance(split, int):
        latent, noise = np.random.SeedSequence(split).spawn(2)
    else:
        index = {"val":1,"test":2}[split]
        latent = np.random.SeedSequence(42).spawn(3)[index]
        noise = np.random.SeedSequence([42,index,200])
    rng = np.random.default_rng(latent)
    y = rng.permutation(np.repeat(np.arange(26),300))
    t = np.arange(max(DURATIONS)*ctx.N)/ctx.FS
    x = np.empty((len(y),len(t)),np.float32)
    for i,label in enumerate(y):
        x[i] = ctx.waveform(ctx.RECIPES[label],rng,t)
    if not isinstance(split,int):
        ref,labels = load_split(DEFAULT_DATA_DIR,split)
        np.testing.assert_array_equal(labels,y)
        np.testing.assert_array_equal(ref,x[:,:ctx.N])
    for j,seed in enumerate([noise,*noise.spawn(max(DURATIONS)-1)]):
        block=x[:,j*ctx.N:(j+1)*ctx.N]
        block[:]=ctx.add_noise(block,20,np.random.default_rng(seed))
    return x,y


def synchronous_residual(w):
    n = w.shape[1]
    signs=1-2*(torch.arange(n//64,device=w.device)%2)
    half=w.reshape(len(w),-1,64)
    periodic=(half*signs[None,:,None]).mean(1)
    return (half-periodic[:,None]*signs[None,:,None]).reshape_as(w)


def row_scores(w, *, subtract_background=True, return_tone_rows=False):
    # Localized S coefficients at a fixed time lattice, computed by windowed
    # demodulation. 1280-sample Hann self-convolution and 320-sample hop.
    w=w.double()
    n=w.shape[1]
    carrier=torch.fft.rfft(w)[:,round(50*n/ctx.FS)]
    carrier=carrier/carrier.abs().clamp_min(1e-10)
    signal = synchronous_residual(w) if subtract_background else w
    L,H=1280,320
    h=torch.hann_window(L//2,device=w.device,dtype=w.dtype)
    win=torch.fft.irfft(torch.fft.rfft(h,n=L).square(),n=L)
    win=win/win.sum()
    frames=signal.unfold(1,L,H)
    k=torch.tensor([8,12,35,45,55,65],device=w.device)
    starts=torch.arange(frames.shape[1],device=w.device)*H/ctx.FS
    f=torch.linspace(5,20,121,dtype=w.dtype,device=w.device)
    # The two local rows are centered at 40/60 Hz. Their passbands cover
    # nearby offsets; search the 5-20 Hz modulation rate via phase evolution.
    idx=torch.arange(L,device=w.device)/ctx.FS
    hz=k*ctx.FS/L
    demod=torch.exp(-2j*math.pi*starts[:,None]*hz[None,:])
    smooth=torch.fft.rfft(w) .abs()[:,None]
    for _ in range(5):
        smooth=F.avg_pool1d(smooth,5,stride=1,padding=2)
    smooth=smooth[:,0]
    peaks=(smooth>smooth.amax(1,keepdim=True)*.007)&(smooth>smooth.roll(1,1))&(smooth>smooth.roll(-1,1))
    def retained(freq):
        ix=(freq*n/ctx.FS).round().long()
        return peaks[:,(ix-1).clamp_min(0)]|peaks[:,ix]|peaks[:,ix+1]
    scans=[]
    for taper in (win,torch.ones_like(win)/L):
        rows=torch.fft.rfft(frames*taper)[:,:,k]*demod
        # Combining frames at candidate modulation frequencies retains phase.
        shift=f-10
        rot=torch.exp(-2j*math.pi*starts[:,None]*shift[None,:])
        response=torch.exp(2j*math.pi*idx[:,None]*shift[None,:]).T@taper.to(torch.complex128)
        plus=(rows[:,:,1]@rot)/frames.shape[1]
        minus=(rows[:,:,0]@rot.conj())/frames.shape[1]
        coherent=(plus*carrier.conj()[:,None]+(minus*carrier.conj()[:,None]).conj())/2
        # Normalize frequency-dependent null variance for overlapping windows.
        # Use the exact squared norm of the aggregate linear filter.
        energy=taper.square().sum().expand_as(f).clone()
        for lag in range(1,min(L//H,frames.shape[1])):
            overlap=(taper[lag*H:]*taper[:-lag*H]).sum()
            energy+=2*(1-lag/frames.shape[1])*overlap*torch.cos(2*math.pi*shift*lag*H/ctx.FS)
        energy=(energy/frames.shape[1]).clamp_min(1e-12)
        var=w.square().mean(1,keepdim=True)/101
        am=2*coherent.abs().square()/(energy*var)
        valid=response.abs()>.1
        am=am.masked_fill(~valid,-1)
        tone=rows[:,:,2:].mean(1).abs().square()/(var*energy[40])
        mag=(plus.abs().square()+minus.abs().square())/(energy*var)
        if not scans:
            hann_tone_rows = tone
            keep=retained(50+f)&retained(50-f)
            peak_am=mag.masked_fill(~(keep&valid),0).amax(1)
            peak_tone=tone.masked_fill(~retained(hz[2:]),0).amax(1)
            scans.extend([(peak_am,peak_tone),(mag.masked_fill(~valid,-1).amax(1),tone.amax(1))])
        scans.append((am.amax(1),tone.amax(1)))
    scores = torch.stack([torch.stack(pair,1) for pair in scans],1)
    return (scores, hann_tone_rows) if return_tone_rows else scores


def classify(old,y,features,cuts=None):
    # Adjust only previously predicted steady-cue families; retain transient decisions.
    pred=old.copy()
    tune=cuts is None
    if tune:
        cuts={}
    for axis,pairs in enumerate((AM_PAIRS,TONE_PAIRS)):
        # Disjoint pairs within each pass. Make tone pass conditional on AM decision.
        for a,b in pairs:
            idx=np.flatnonzero((pred==a)|(pred==b))
            s=features[idx,axis]
            key=f"{a}_{b}"
            if tune:
                options=(4,5,6,7,8,9,10,12,14,16,18,20)
                best=max(options,key=lambda v:np.sum(np.where(s>v,b,a)==y[idx]))
                cuts[key]=best if np.sum(np.where(s>best,b,a)==y[idx])>np.sum(pred[idx]==y[idx]) else None
            if cuts[key] is not None:
                pred[idx]=np.where(s>cuts[key],b,a)
    return pred,cuts


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    evaluate,bases=ctx.frozen_short(),frozen.notch_harmonic.bank()
    cuts={}
    report={"device":torch.cuda.get_device_name(),"blind_seeds":BLIND,"results":{}}
    for split in ("val","test",*BLIND):
        x,y=records(split)
        old=frozen.predict(np.ascontiguousarray(x[:,:4*ctx.N]),evaluate,bases)
        if split in ("val","test"):
            with np.load(frozen.midpoint.OUT/f"{split}.npz") as ref:
                np.testing.assert_array_equal(old,ref["y_pred"])
        row=dict(n=len(y),baseline=int(sum(old==y)))
        for blocks in DURATIONS:
            # After the local event ends the modulation continues. A common
            # start at 0.2 s prevents RMS steps from generating spurious rows.
            w=torch.from_numpy(x[:,ctx.N:blocks*ctx.N])
            features=torch.cat([row_scores(v.cuda()) for v in w.split(64)]).cpu().numpy()
            for j,mode in enumerate(MODES):
                key=f"{blocks}_{mode}"
                pred,cut=classify(old,y,features[:,j],cuts.get(key))
                if split=="val":
                    cuts[key]=cut
                row[key]=int(sum(pred==y))
        if split=="val":
            # Predeclared choice among the three improved-FHSCST windows.
            report["selected"]=max([f"{b}_paired_complex" for b in DURATIONS],key=row.get)
            report["cuts"]=cuts
        report["results"][str(split)]=row
        (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
        print(split,row,flush=True)


if __name__=="__main__":
    main()
