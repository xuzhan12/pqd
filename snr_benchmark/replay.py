"""Replay the archived baseline checkpoints on their matching CUDA test sets."""
import json
from pathlib import Path

import numpy as np
import torch

from snr_benchmark.data import CONDITIONS, DEFAULT_DATA_DIR, noisy_split, sha256
from snr_benchmark.models import build_model
from snr_benchmark.train_eval import predict


def main():
    for condition in CONDITIONS:
        folder = Path("experiments/ieee1159_26_snr") / condition / "dual_spectral_bands"
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        x, y = noisy_split(DEFAULT_DATA_DIR, "test", condition, 42)
        if sha256(x) != metrics["data_sha256"]["test"]:
            raise ValueError(f"{condition}: test data hash mismatch")
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        model = build_model("dual_spectral_bands", 26, n_samples=x.shape[1]).cuda()
        model.load_state_dict(checkpoint["model"])
        inputs = torch.from_numpy(x).cuda().sub_(checkpoint["mean"]).div_(checkpoint["std"])
        prediction = predict(model, inputs, 128)
        with np.load(folder / "predictions.npz") as saved:
            np.testing.assert_array_equal(y, saved["y_true"])
            np.testing.assert_array_equal(prediction, saved["y_pred"])
        print(f"{condition}: {(prediction == y).sum()}/{len(y)}")


if __name__ == "__main__":
    main()
