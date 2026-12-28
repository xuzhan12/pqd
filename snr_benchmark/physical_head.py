"""20 dB fixed-benchmark experiment: train a physical-feature head on a frozen RepVGG."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import avg_pool1d

from snr_benchmark.data import DEFAULT_DATA_DIR, noisy_split, sha256
from snr_benchmark.models import build_model
from snr_benchmark.tone_bound import pair_error_rate, tone_pair_errors

BASE = Path("experiments/ieee1159_26_snr/20dB/dual_spectral_bands")
OUT = Path("experiments/physical_head26_20db_seed42")


def physical(x):
    n = x.shape[1]
    t = torch.arange(n, device=x.device)/6400
    carrier = torch.exp(2j*torch.pi*50*t)
    coefficient = 2*(x*carrier.conj()).mean(1,keepdim=True)
    ref = (coefficient/coefficient.abs().clamp_min(1e-5)*carrier).real
    # Fit one amplitude step over the generator's admissible interval using
    # only measured samples. Compare with the known nominal unit amplitude.
    starts = torch.arange(160,481,8,device=x.device)
    lengths = torch.arange(256,641,8,device=x.device)
    ends = starts[:,None]+lengths
    def integrals(signal):
        sums = nn.functional.pad(signal.cumsum(1),(1,0))
        return sums[:,ends]-sums[:,starts,None]
    energy = integrals(ref.square()).clamp_min(1)
    dot = integrals((x-ref)*ref)
    k = (dot.square()/energy).flatten(1).argmax(1)
    b = torch.arange(len(x),device=x.device)
    i,j = k//len(lengths),k%len(lengths)
    gain = (dot/energy)[b,i,j]
    index = torch.arange(n,device=x.device)
    mask = (index>=starts[i,None]) & (index<ends[i,j,None])
    level = 1+gain[:,None]*mask
    residual = x-level*ref
    # Coherent tone amplitudes; band-specific max and RMS after step removal.
    amp = 2*torch.fft.rfft(residual).abs()/n
    tones = amp[:,[35,45,55,65]]
    side = 2*torch.fft.rfft(residual*ref).abs()/n
    features = [gain[:,None],coefficient.abs(),amp[:,1:85], tones.amax(1,keepdim=True),
                side[:,1:7], amp[:,100:241].amax(1,keepdim=True)]
    for width in (4,16,64):
        smooth = avg_pool1d(residual[:,None],width,stride=max(1,width//4))[:,0]
        features.extend((smooth.amax(1,keepdim=True),smooth.amin(1,keepdim=True)))
    return torch.cat(features,1)


def main():
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    checkpoint = torch.load(BASE/"best.pt",map_location="cpu",weights_only=True)
    net = build_model("dual_spectral_bands",26).cuda().eval()
    net.load_state_dict(checkpoint["model"])
    baseline = json.loads((BASE/"metrics.json").read_text())
    def features(split):
        wave,y = noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
        assert sha256(wave)==baseline["data_sha256"][split]
        parts = []
        with torch.no_grad():
            for raw in torch.from_numpy(wave).split(128):
                x=raw.cuda()
                logits=net((x-checkpoint["mean"])/checkpoint["std"])["logits"]
                parts.append(torch.cat((logits,physical(x)),1))
        return torch.cat(parts),torch.from_numpy(y).cuda()
    train,y = features("train")
    val,yv = features("val")
    mean,sd=train.mean(0),train.std(0).clamp_min(1e-6)
    head=nn.Sequential(nn.Linear(train.shape[1],160),nn.LayerNorm(160),nn.SiLU(),
                       nn.Dropout(.15),nn.Linear(160,26)).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    best=float((val[:,:26].argmax(1)==yv).float().mean())
    state=None
    best_epoch=0
    for epoch in range(1,61):
        head.train()
        for idx in torch.randperm(len(y),device="cuda").split(256):
            logits=train[idx,:26]+head((train[idx]-mean)/sd)
            loss=nn.functional.cross_entropy(logits,y[idx],label_smoothing=.02)
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            score=float(((val[:,:26]+head((val-mean)/sd)).argmax(1)==yv).float().mean())
        if score>best:
            best,best_epoch=score,epoch
            state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        if epoch-best_epoch>=12:
            break
    test,yt=features("test")
    if state is not None:
        head.load_state_dict(state)
    with torch.no_grad():
        pred=(test[:,:26]+(head((test-mean)/sd) if state is not None else 0)).argmax(1)
    old=test[:,:26].argmax(1)
    np.testing.assert_array_equal(old.cpu().numpy(),np.load(BASE/"predictions.npz")["y_pred"])
    rate=pair_error_rate(tone_pair_errors(20,trials=112000,chunk=5600,seed=42))
    report=dict(seed=42,device=torch.cuda.get_device_name(0),best_epoch=best_epoch,
                validation_accuracy=best,baseline_correct=int((old==yt).sum()),
                correct=int((pred==yt).sum()),n=len(yt),gained=int(((pred==yt)&(old!=yt)).sum()),
                lost=int(((pred!=yt)&(old==yt)).sum()),estimated_tone_pair_error=float(rate),
                data_sha256=baseline["data_sha256"])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    torch.save(dict(head=state,mean=mean.cpu(),std=sd.cpu()),OUT/"head.pt")
    np.savez_compressed(OUT/"predictions.npz",y_true=yt.cpu().numpy(),y_pred=pred.cpu().numpy())
    print(report,flush=True)


if __name__=="__main__":
    main()
