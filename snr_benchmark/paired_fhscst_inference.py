"""Label-free inference for the validation-selected paired FHSCST configuration."""
import json

import numpy as np
import torch

from snr_benchmark import paired_fhscst as trial
from snr_benchmark import frozen_context as frozen
from snr_benchmark import nested_context as ctx


@torch.no_grad()
def predict(waveforms, evaluate, bases):
    """Classify a batch of 6,400 Hz, 2.4 s waveform prefixes on the trained GPU model."""
    spec = json.loads((trial.OUT/"metrics.json").read_text())
    key = spec["selected"]
    length = int(key.split("_")[0])*ctx.N
    x = np.asarray(waveforms, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < length:
        raise ValueError(f"Expected a batch with at least {length} samples per waveform")
    old = frozen.predict(np.ascontiguousarray(x[:, :4*ctx.N]), evaluate, bases)
    tail = torch.from_numpy(np.ascontiguousarray(x[:, ctx.N:length]))
    features = torch.cat([trial.row_scores(v.cuda())[:,2] for v in tail.split(64)]).cpu().numpy()
    result, _ = trial.classify(old, None, features, spec["cuts"][key])
    return result
