"""Validation-only diagnostic for clean FHSCST inference (fixed checkpoint)."""
from pathlib import Path

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm

from snr_benchmark.data import DEFAULT_DATA_DIR, load_split
from snr_benchmark.run_fhscst import build
from snr_benchmark.train_eval import predict


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    folder = Path("experiments/paper_frontends26_seed42/clean/fhscst")
    ckpt = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    net = build("fhscst",26,1280,6400).eval()
    net.load_state_dict(ckpt["model"])
    def sample(split,n):
        x,y = load_split(DEFAULT_DATA_DIR,split)
        index = np.random.default_rng(42).choice(len(y),n,replace=False)
        return (torch.from_numpy(x[index])-ckpt["mean"])/ckpt["std"],y[index]
    val,y = sample("val",780)
    clean,_ = sample("train",2048)
    print("original",int((predict(net,val,32)==y).sum()),len(y),flush=True)
    for module in net.modules():
        if isinstance(module,_BatchNorm):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    for batch in clean.split(32):
        net(batch)
    net.eval()
    print("train-only BN recalibration",int((predict(net,val,32)==y).sum()),len(y),flush=True)


if __name__ == "__main__":
    main()
