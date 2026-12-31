"""Paired injection, tone detection and two-factor AM study at nominal 20 dB."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import paired_fhscst as model

OUT = Path("experiments/ch3_paired_validation_20db")
FREQ = np.array([175, 225, 275, 325])
DURATIONS = (4, 8, 12)
SEED = 270314
FS = 6400


def save_table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fidelity():
    rng = np.random.default_rng(SEED)
    rows = []
    for blocks in DURATIONS:
        n = (blocks-1)*1280
        t = torch.arange(n, device="cuda", dtype=torch.float64)/FS
        for harmonic in (False, True):
            results = {}
            for _ in range(10):
                def uniform(lo, hi):
                    return torch.from_numpy(rng.uniform(lo, hi, (32,1))).cuda()
                phase = 2*np.pi*50*t + uniform(0, 2*np.pi)
                base = phase.sin()
                if harmonic:
                    for order, limits in [(3,(.04,.12)),(5,(.02,.07))]:
                        base += uniform(*limits)*(order*phase+uniform(0,2*np.pi)).sin()
                noise = torch.from_numpy(rng.normal(size=(32,n))).cuda()
                power = base.reshape(32,-1,1280).square().mean(-1,keepdim=True)
                noisy = base + (noise.reshape(32,-1,1280)*torch.sqrt(power/100)).reshape_as(base)
                resid = model.synchronous_residual(noisy)
                def amplitude(signal, freq):
                    return 2*(signal*torch.exp(-2j*np.pi*freq*t)).mean(1).abs()
                def add(key, value):
                    results.setdefault(key, []).extend(value.cpu().tolist())
                for freq in ([50,150,250] if harmonic else [50]):
                    before, after = amplitude(noisy,freq), amplitude(resid,freq)
                    add(f'power_before_{freq}', before.square()/2)
                    add(f'power_after_{freq}', after.square()/2)
                    ratio = after/before
                    add(f"background_{freq}_power_ratio",ratio.square())
                fm = uniform(5,20)
                am = base*uniform(.01,.06)*(2*np.pi*fm*t+uniform(0,2*np.pi)).sin()
                tone_amp, tone_phase = uniform(.005,.019), uniform(0,2*np.pi)
                for key, delta, frequencies in [
                    ("AM",am,[50-fm,50+fm]),
                    *((str(f),tone_amp*(2*np.pi*f*t+tone_phase).sin(),[f]) for f in FREQ)
                ]:
                    paired = model.synchronous_residual(noisy+delta)-resid
                    for side,freq in enumerate(frequencies):
                        add(f"retention_{key}_{side}",amplitude(paired,freq)/amplitude(delta,freq))
            for metric, vals in results.items():
                rows.append(dict(seconds=blocks/5, harmonic=int(harmonic),metric=metric,
                                 n=len(vals),p05=np.quantile(vals,.05),median=np.median(vals),
                                 p95=np.quantile(vals,.95),maximum=max(vals)))
    save_table("fidelity.csv",rows)


def compare(data):
    model.DEFAULT_DATA_DIR = data
    cuts = {}
    factorial, tone_results = [], []
    for split in ("val","test"):
        x, y = model.records(split)
        idx = np.flatnonzero(np.isin(y,[0,4,5,15,9,16]))
        labels = y[idx]
        # Read injected tone identity from clean first-block Fourier coefficients
        # for evaluation only; all four rows are scanned by the detector.
        clean = np.load(data/f"X_{split}.npy",mmap_mode="r")[idx]
        spectrum = 2*np.abs(np.fft.rfft(clean,axis=1)[:,FREQ//5])/clean.shape[1]
        positive_tones = spectrum[np.isin(labels,[9,16])]
        assert np.all(positive_tones.max(1) >= .00499)
        assert np.all(np.sort(positive_tones,axis=1)[:,-2] < 1e-6)
        truth_f = FREQ[spectrum.argmax(1)]
        for blocks in DURATIONS:
            windows = torch.from_numpy(x[idx,1280:blocks*1280])
            scores, tone_rows = [], []
            for batch in windows.split(48):
                batch = batch.cuda()
                residual, tones = model.row_scores(batch,return_tone_rows=True)
                raw = model.row_scores(batch,subtract_background=False)
                scores.append(torch.cat((raw[:,:2,0],residual[:,:2,0]),1).cpu().numpy())
                tone_rows.append(tones.cpu().numpy())
            scores, tones = np.concatenate(scores), np.concatenate(tone_rows)
            neg = np.isin(labels,[0,4])
            pos = np.isin(labels,[5,15])
            def threshold(key, values):
                if split=="val":
                    cuts[key]=float(np.quantile(values[neg],.99,method="higher"))
                return cuts[key]
            for j,mode in enumerate(("raw_gate","raw_fixed","residual_gate","residual_fixed")):
                values=scores[:,j]
                cut=threshold(f"{blocks}_{mode}",values)
                yes=values>cut
                factorial.append(dict(split=split,seconds=blocks/5,mode=mode,cut=cut,
                    tp=sum(yes&pos),positive=sum(pos),fp=sum(yes&neg),negative=sum(neg)))
            maximum=tones.max(1)
            cut=threshold(f"{blocks}_tone",maximum)
            yes=maximum>cut
            for bg, positive in [(0,9),(4,16)]:
                null=labels==bg
                for j,f in enumerate(FREQ):
                    sub=(labels==positive)&(truth_f==f)
                    tone_results.append(dict(split=split,seconds=blocks/5,background=bg,hz=f,
                        cut=cut,positive=sum(sub),detected=sum(sub&yes),
                        identified=sum(sub&yes&(tones.argmax(1)==j)),
                        neg=sum(null),scan_fp=sum(null&yes),row_fp=sum(null&(tones[:,j]>cut))))
            print(split,blocks,flush=True)
        del x
    save_table("factorial.csv",factorial)
    save_table("tones.csv",tone_results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    data=parser.parse_args().data
    OUT.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available()
    fidelity()
    compare(data)
    metadata=dict(seed=SEED, official_seed=42,snr_db=20, fs=FS, total_seconds=[.8,1.6,2.4],
        nominal_fpr=.01, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        cuda=torch.version.cuda, numpy=np.__version__,python=platform.python_version(),
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(data.glob("*_*.npy"))
                if "train" not in p.name})
    (OUT/"metadata.json").write_text(json.dumps(metadata,indent=2))
