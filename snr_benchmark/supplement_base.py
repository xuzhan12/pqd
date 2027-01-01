from pathlib import Path
import os, sys, json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(os.environ.get('PQD_ROOT',ROOT))
from snr_benchmark import paired_fhscst as fh, frozen_fractional as final
from snr_benchmark.data import DEFAULT_DATA_DIR, noisy_split, sha256
from snr_benchmark.models import build_model
BASE=Path('experiments/ieee1159_26_snr/20dB/dual_spectral_bands')
META=json.loads((BASE/'metrics.json').read_text())
OUT=ROOT/'experiments/supplement26'
OUT.mkdir(exist_ok=True)
def pipeline():
    cuts=json.loads((final.first.OUT/'metrics.json').read_text())['cuts']
    notch=json.loads((final.notch.OUT/'metrics.json').read_text())['cut']
    ev=fh.ctx.frozen_short()
    bank=final.notch.notch_harmonic.bank()
    return lambda x:final.predict(x,ev,bank,cuts,notch)[1]
if __name__=='__main__':
    x,y=fh.records('test')
    ck=torch.load(BASE/'best.pt',map_location='cuda',weights_only=True)
    print(ck.keys(),flush=True)
    net=build_model('dual_spectral_bands',26).cuda().eval()
    net.load_state_dict(ck['model'])
    with torch.no_grad():
        raw=torch.from_numpy(x[:,:1280]).cuda()
        z=(raw-ck['mean'])/ck['std']
        short=torch.cat([net(v)['logits'].argmax(1) for v in z.split(256)]).cpu().numpy()
        print('short',sum(short==y),flush=True)
        full=pipeline()(x)
        print('full',sum(full==y),flush=True)
        assert sum(short==y)==7026 and sum(full==y)==7773
        (OUT/'baseline.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),version=torch.__version__,waveforms=sha256(x),labels=sha256(y),short=7026,full=7773,n=len(y))))
