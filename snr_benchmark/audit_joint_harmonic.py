"""Independent 20 dB audit using new waveforms and new noise, after model selection."""
import json

import numpy as np
import torch

from data.generate_ieee1159_26 import FS,N,RECIPES,waveform
from snr_benchmark.data import add_noise
from snr_benchmark.joint_harmonic import BASE,PHYS,OUT,Correction,build_model,components,physical


@torch.no_grad()
def main():
    latent, noise = [np.random.default_rng(s) for s in np.random.SeedSequence(20261229).spawn(2)]
    y=latent.permutation(np.repeat(np.arange(len(RECIPES)),300))
    t=np.arange(N)/FS
    x=add_noise(np.stack([waveform(RECIPES[k],latent,t) for k in y]),20,noise)
    ck=torch.load(BASE/"best.pt",map_location="cuda",weights_only=True)
    rep=build_model("dual_spectral_bands",26).cuda().eval()
    rep.load_state_dict(ck["model"])
    prev=torch.load(PHYS/"head.pt",map_location="cuda",weights_only=True)
    old_head=Correction(len(prev["mean"])).cuda().eval()
    old_head.load_state_dict(prev["head"])
    fit=torch.load(OUT/"head.pt",map_location="cuda",weights_only=True)
    new_head=Correction(len(fit["mean"])).cuda().eval()
    if fit["model"] is not None:
        new_head.load_state_dict(fit["model"])
    old,new=[],[]
    for batch in torch.from_numpy(x).split(128):
        w=batch.cuda()
        z=rep((w-ck["mean"])/ck["std"])["logits"]
        z=z+old_head((torch.cat((z,physical(w)),1)-prev["mean"])/prev["std"])
        old.extend(z.argmax(1).cpu().tolist())
        z=z+fit["weight"]*new_head((components(w)-fit["mean"])/fit["std"])
        new.extend(z.argmax(1).cpu().tolist())
    result=dict(audit_seed=20261229,n=len(y),previous_correct=int(np.sum(y==old)),correct=int(np.sum(y==new)))
    (OUT/"fresh_seed.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
