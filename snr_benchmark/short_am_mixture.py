"""Conditional mixture overlap for six AM pairs observed for 0.2 s at 20 dB."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from data.generate_ieee1159_26 import FS, N, RECIPES, waveform


def sample_overlap(label, rng, time, device):
    # Reveal grid offsets, base waveform and class pair but hide the grid indices.
    seeds = rng.integers(2**62, size=32)
    def waves(recipe):
        a = [waveform(recipe, np.random.default_rng(s), time) for s in seeds]
        return torch.tensor(np.stack(a), dtype=torch.float64, device=device)
    base = waves(RECIPES[label])
    carrier = waves((3,)) if label == 12 else base
    def grid(n, low, high):
        points = (rng.random((len(base), 1)) + np.arange(n)) / n
        return torch.from_numpy(low + (high-low)*points).to(device)
    freq, phase, depth = grid(4, 5, 20), grid(8, 0, 2*np.pi), grid(8, .01, .06)
    t = torch.from_numpy(time).to(device)
    angles = 2*math.pi*freq[:, :, None, None]*t + phase[:, None, :, None]
    side = (carrier[:, None, None]*angles.sin()).flatten(1, 2)
    d = depth[:, None, :]
    distance = side.square().sum(-1, keepdim=True)*d.square()
    cross = (side*base[:, None]).sum(-1, keepdim=True)*d
    var0 = base.square().mean(-1)[:, None, None, None]/100
    var1 = var0 + ((2*cross + distance)/(100*N))[:, None]
    # Under H0, equal-prior Bayes error = E[min(1, p1/p0)] / 2.
    z = torch.randn(len(base), 128, N, device=device, dtype=torch.float64)
    noise = z*var0.squeeze(-1).sqrt()
    rss = noise.square().sum(-1)[:, :, None, None]
    dot = (noise @ side.transpose(1, 2))[:, :, :, None]*d[:, None]
    ll = .5*(rss*(1/var0-1/var1) + (2*dot-distance[:, None])/var1
             - N*torch.log(var1/var0))
    log_ratio = torch.logsumexp(ll.flatten(2), 2)-math.log(256)
    return .5*log_ratio.clamp(max=0).exp().mean(1).cpu().numpy()


def main():
    seed = 173010
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rows = []
    for a, b in [(0,5),(4,15),(8,17),(2,11),(10,18),(12,20)]:
        assert set(RECIPES[a]) ^ set(RECIPES[b]) == {5}
        err = np.concatenate([sample_overlap(a, rng, np.arange(N)/FS, "cuda")
                              for _ in range(48)])
        rows.append(dict(pair=[a,b], oracle_error=err.mean(),
                         se=err.std(ddof=1)/np.sqrt(len(err))))
    risk = sum(v["oracle_error"] for v in rows)*2/26
    se = np.linalg.norm([v["se"] for v in rows])*2/26
    report = dict(seed=seed, device=torch.cuda.get_device_name(), rows=rows,
                  latent_per_pair=1536, noise_per_latent=128, overall_error_floor_estimate=risk,
                  monte_carlo_se=se, expected_errors_per_7800=7800*risk)
    out = Path("experiments/short_am_mixture26_20db/metrics.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
