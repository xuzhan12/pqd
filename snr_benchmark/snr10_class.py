"""Frozen 26-class benchmark at 10 dB with an exact 20 dB control."""
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import numpy as np
import torch
import scipy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/snr10_26"
os.chdir(os.environ["PQD_ROOT"])
from . import frozen_upstream_snr as run
from .supplement_base import BASE, build_model
from .data import sha256


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


@torch.no_grad()
def main():
    torch.manual_seed(42)
    ref = ROOT / "experiments/frozen_upstream_snr26/environment.json"
    hashes = json.loads(ref.read_text())["hashes"]
    paths = [Path(k.replace(chr(92), "/")) for k in hashes]
    for name in ("X_val.npy","y_val.npy"):
        paths.append(run.ctx.DEFAULT_DATA_DIR / name)
    paths.append(run.final.OUT / "test.npz")
    actual = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for p, expected in zip(paths, hashes.values()):
        assert actual[p.as_posix()] == expected, p
    dump("environment.json", dict(python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),hashes=actual))
    print("Verified archived model, thresholds and test dataset.", flush=True)
    bank = run.final.notch.notch_harmonic.bank()
    ev = run.ctx.frozen_short()
    ck = torch.load(BASE / "best.pt", map_location="cuda", weights_only=True)
    net = build_model("dual_spectral_bands",26).cuda().eval()
    net.load_state_dict(ck["model"])
    results = {}
    for db in (20,10):
        x, y = run.condition(db)
        print("input",db,x.shape,flush=True)
        z = (torch.from_numpy(x[:,:1280]).cuda()-ck["mean"])/ck["std"]
        short = torch.cat([net(v)["logits"].argmax(1) for v in z.split(256)]).cpu().numpy()
        print("short",db,int((y==short).sum()),flush=True)
        _, middle = run.stage(x,ev,bank)
        print("middle",db,int((y==middle).sum()),flush=True)
        long, full = run.final.predict(x,ev,bank,run.CUTS,run.NOTCH)
        if db==20:
            with np.load(run.final.OUT / "test.npz") as a:
                for k, data in [("y_true", y), ("baseline",long), ("y_pred",full)]:
                    np.testing.assert_array_equal(data,a[k])
            assert [int((p==y).sum()) for p in [short,middle,long,full]] == [7026,7729,7767,7773]
            labels = y.copy()
        else:
            np.testing.assert_array_equal(labels,y)
        assert np.bincount(y).tolist() == [300]*26
        row = dict(waveforms=sha256(x),labels=sha256(y),n=len(y),stages={})
        with (OUT/f"confusion_{db}.csv").open("w",newline="") as fp:
            writer=csv.writer(fp)
            writer.writerow(["stage","actual","predicted","count"])
            for key,p in zip(("short","middle","long","final"),(short,middle,long,full)):
                cm=np.bincount(26*y+p,minlength=676).reshape(26,26)
                f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
                row["stages"][key]=dict(correct=int(cm.trace()),accuracy=float(cm.trace()/len(y)),
                    macro_f1=float(f1.mean()),predictions=sha256(p))
                for i,j in zip(*np.nonzero(cm)):
                    writer.writerow([key,i,j,cm[i,j]])
        results[str(db)]=row
        dump("classification.json",results)
        print(db,row["stages"]["final"],flush=True)
        np.savez_compressed(OUT/f"class_{db}.npz",y=y,short=short,middle=middle,long=long,final=full)
        del x


if __name__ == "__main__":
    main()