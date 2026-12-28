"""Train the fixed spectral RepVGG from cached raw and NCME fundamental pairs."""
import argparse
import json


import numpy as np
import torch
from torch import nn

from snr_benchmark.data import DEFAULT_DATA_DIR, SPLITS, noisy_split, sha256
from snr_benchmark.models import build_model
from snr_benchmark.prepare_ncme import ROOT, cache_path
from snr_benchmark.train_eval import Recipe, seed_everything, train_and_evaluate


class ModeRows(nn.Module):
    def __init__(self, morlet, n_low):
        super().__init__()
        self.morlet = morlet
        self.n_freqs = morlet.n_freqs
        self.n_low = n_low

    @torch.no_grad()
    def forward(self, pair):
        raw, mode = pair.unbind(1)
        return torch.cat((self.morlet(mode)[:, :self.n_low],
                          self.morlet(raw-mode)[:, self.n_low:]), 1)


def augment_pair(pair, recipe):
    # Shared time shifts and gain; training-only additive noise goes to residual.
    raw, mode = pair.unbind(1)
    shift = torch.randint(-recipe.input_time_shift, recipe.input_time_shift+1,
                          (len(pair),), device=pair.device)
    idx = (torch.arange(raw.shape[1],device=pair.device)[None]-shift[:,None]) % raw.shape[1]
    gain = 1 + recipe.input_scale_jitter * torch.randn(len(raw),1,device=pair.device)
    return torch.stack((raw.gather(1,idx)*gain + recipe.input_noise_std*torch.randn_like(raw),
                        mode.gather(1,idx)*gain), 1)


def train(condition):
    recipe = Recipe(epochs=100, seed=42)
    seed_everything(recipe.seed)
    folder = ROOT / condition / "ncme"
    if (folder/"metrics.json").exists():
        return
    splits, hashes, cap = {}, {}, {}
    for split in SPLITS:
        x,y = noisy_split(DEFAULT_DATA_DIR, split, condition, recipe.seed)
        with np.load(cache_path(condition, split, x)) as cached:
            mode = cached["mode"]
            cap[split] = float(np.mean(cached["iterations"]==80))
        hashes[split] = sha256(x)
        splits[split] = np.stack((x,mode), axis=1), y
    meta = json.loads((DEFAULT_DATA_DIR/"dataset_stats.json").read_text())
    net = build_model("dual_spectral_bands",26)
    front = net.frontend
    front.scalogram = ModeRows(front.scalogram, front.n_low)
    info = dict(label="NCME + spectral RepVGG", model="ncme", condition=condition,
                class_names=meta["class_names"],data_sha256=hashes,iteration_cap_fraction=cap)
    train_and_evaluate(net,splits,recipe,folder,info,device="cuda",augment_fn=augment_pair,
                       normalization_source=splits["train"][0][:,0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions",nargs="+",default=["20dB","30dB","40dB","clean"])
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.7)
    for condition in args.conditions:
        train(condition)
