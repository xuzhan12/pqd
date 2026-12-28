"""Paired ablation of a cycle-synchronous residual and multiresolution STFT branch."""
import json

import numpy as np
import torch
from torch import nn

from snr_benchmark.data import DEFAULT_DATA_DIR, noisy_split, sha256
from snr_benchmark.models import build_model
from snr_benchmark.physical_head import BASE, OUT as PHYS, physical

OUT = PHYS.parent / "sync_stft26_20db_seed42"


def time_frequency(x):
    # Ten cycles at 50 Hz and 6400 samples/s: least-squares projection
    # onto the space of periodic waveforms, allowing one gain per cycle.
    cycles = x.reshape(-1, 10, 128)
    template = cycles.mean(1)
    gain = (cycles * template[:, None]).sum(2) / template.square().sum(1, keepdim=True).clamp_min(1e-8)
    residual = (cycles - gain[:, :, None] * template[:, None]).flatten(1)
    periodic = torch.fft.rfft(template).abs() / 128
    features = [gain, periodic[:, 1:26]]
    for size in (64, 256, 640):
        window = torch.hann_window(size, device=x.device)
        coeff = torch.stft(residual, n_fft=size, hop_length=size//8, window=window,
                           center=False, return_complex=True)
        magnitude = torch.log1p(10 * coeff.abs() / window.sum())
        features.extend([magnitude.mean(-1), magnitude.amax(-1)])
    return torch.cat(features, 1)


class Correction(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),
                         nn.Dropout(.15),nn.Linear(160,26))


def main():
    torch.manual_seed(42)
    gpu = torch.device("cuda")
    model = build_model("dual_spectral_bands",26).to(gpu).eval()
    ck = torch.load(BASE/"best.pt",map_location=gpu,weights_only=True)
    model.load_state_dict(ck["model"])
    prev = torch.load(PHYS/"head.pt",map_location=gpu,weights_only=True)
    old_head = Correction(len(prev["mean"])).to(gpu).eval()
    old_head.load_state_dict(prev["head"])
    hashes = json.loads((BASE/"metrics.json").read_text())["data_sha256"]

    @torch.no_grad()
    def load(split):
        x, y = noisy_split(DEFAULT_DATA_DIR,split,"20dB",42)
        assert sha256(x)==hashes[split]
        outputs, maps = [], []
        for batch in torch.from_numpy(x).split(128):
            batch = batch.to(gpu)
            logits = model((batch-ck["mean"])/ck["std"])["logits"]
            feat = torch.cat((logits, physical(batch)),1)
            outputs.append(logits + old_head((feat-prev["mean"])/prev["std"]))
            maps.append(time_frequency(batch))
        return torch.cat(outputs), torch.cat(maps), torch.from_numpy(y).to(gpu)

    train, val = load("train"), load("val")
    OUT.mkdir(parents=True,exist_ok=True)
    def inputs(split, enabled):
        logits, maps, labels = split
        return torch.cat([logits, maps if enabled else torch.zeros_like(maps)],1)

    variants = {}
    for name, enabled in [("capacity_control",False),("sync_stft",True)]:
        torch.manual_seed(42)
        tr, va = inputs(train,enabled), inputs(val,enabled)
        mean, sd = tr.mean(0),tr.std(0).clamp_min(1e-6)
        tr,va = (tr-mean)/sd,(va-mean)/sd
        net=Correction(tr.shape[1]).to(gpu)
        opt=torch.optim.AdamW(net.parameters(),lr=.0007)
        best = float((val[0].argmax(1)==val[2]).float().mean())
        epoch_best, state = 0,None
        active_score, active_epoch, active_state = -1.,0,None
        for epoch in range(1,61):
            net.train()
            for idx in torch.randperm(len(tr),device=gpu).split(256):
                logits=train[0][idx]+net(tr[idx])
                loss=nn.functional.cross_entropy(logits,train[2][idx],label_smoothing=.02)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                score=float(((val[0]+net(va)).argmax(1)==val[2]).float().mean())
            if score>active_score:
                active_score,active_epoch=score,epoch
                active_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            if score>best:
                best,epoch_best=score,epoch
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            if epoch-epoch_best>=12:
                break
        if active_state is not None:
            active_net=Correction(tr.shape[1]).to(gpu).eval()
            active_net.load_state_dict(active_state)
            variants[name+"_active"]=(enabled,active_net,mean,sd,active_epoch,active_score)
            torch.save(dict(state=active_state,mean=mean.cpu(),std=sd.cpu()),OUT/(name+"_active.pt"))
        if state is not None:
            net.load_state_dict(state)
        variants[name]=(enabled,net if state is not None else None,mean,sd,epoch_best,best)
        torch.save(dict(state=state,mean=mean.cpu(),std=sd.cpu()),OUT/(name+".pt"))
    test=load("test")
    logits,_,y=test
    before=logits.argmax(1)
    np.testing.assert_array_equal(before.cpu().numpy(),np.load(PHYS/"predictions.npz")["y_pred"])
    result=dict(seed=42,device=torch.cuda.get_device_name(),data_sha256=hashes,n=len(y),
                previous_correct=int((before==y).sum()),models={})
    for name,(enabled,net,mean,sd,epoch,best) in variants.items():
        with torch.no_grad():
            correction=net((inputs(test,enabled)-mean)/sd) if net is not None else 0
            pred=(logits+correction).argmax(1)
        result["models"][name]=dict(best_epoch=epoch,val_accuracy=best,correct=int((pred==y).sum()),
            gained=int(((pred==y)&(before!=y)).sum()),lost=int(((pred!=y)&(before==y)).sum()))
        np.savez_compressed(OUT/(name+".npz"),y_true=y.cpu().numpy(),y_pred=pred.cpu().numpy())
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
