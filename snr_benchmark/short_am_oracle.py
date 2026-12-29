"""Estimate short-window AM oracle error on six disjoint class pairs at 20 dB."""
import json
from pathlib import Path

import numpy as np
import torch

from data.generate_ieee1159_26 import FS, N, RECIPES, waveform


class ZeroDepth:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.choice = self.rng.choice

    def uniform(self, low, high):
        value = self.rng.uniform(low, high)
        return 0. if (low, high) == (.01, .06) else value


def main():
    seed = 173009
    rng = np.random.default_rng(seed)
    time = np.arange(N) / FS
    rows = []
    for base, am in [(0, 5), (4, 15), (8, 17), (2, 11), (10, 18), (12, 20)]:
        assert set(RECIPES[base]) ^ set(RECIPES[am]) == {5}
        errors = []
        for _ in range(16):
            seeds = rng.integers(2**62, size=128)
            def batch(factory):
                waves = [waveform(RECIPES[am], factory(s), time) for s in seeds]
                return torch.as_tensor(np.stack(waves), device="cuda", dtype=torch.float64)
            m0, m1 = batch(ZeroDepth), batch(np.random.default_rng)
            delta = (m1-m0).norm(dim=1, keepdim=True)
            v0, v1 = [m.square().mean(1, keepdim=True)/100 for m in (m0, m1)]
            # Parallel and orthogonal noise energies suffice for two isotropic Gaussians.
            z = torch.from_numpy(rng.normal(size=(128, 256))).cuda()
            perp = torch.from_numpy(rng.chisquare(N-1, size=(128, 256))).cuda()
            def decide(u, v):
                rss0 = perp*v + u.square()
                rss1 = perp*v + (u-delta).square()
                return rss0/v0-rss1/v1 > N*torch.log(v1/v0)
            fp = decide(z*v0.sqrt(), v0)
            fn = ~decide(delta+z*v1.sqrt(), v1)
            errors.extend(((fp.double()+fn.double()).mean(1)/2).cpu().tolist())
        rows.append(dict(pair=[base, am], error=np.mean(errors),
                         se=np.std(errors, ddof=1)/np.sqrt(len(errors))))
    risk = sum(r["error"] for r in rows)*2/26
    se = np.linalg.norm([r["se"] for r in rows])*2/26
    report = dict(seed=seed, device=torch.cuda.get_device_name(), latent_per_pair=2048,
                  noise_per_latent=256, rows=rows, population_error_floor_estimate=risk,
                  monte_carlo_se=se, expected_errors_on_7800=7800*risk)
    out = Path("experiments/short_am_oracle26_20db/metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
