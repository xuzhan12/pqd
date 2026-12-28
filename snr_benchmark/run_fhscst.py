"""Run the fixed 26-class network with the FHSCST front-end."""
from snr_benchmark import run
from snr_benchmark.models import build_model
from snr_benchmark.train_eval import seed_everything
from models.fhscst import FastHannRows


def build(name, n_classes, n_samples, fs):
    if name != "fhscst":
        raise ValueError(name)
    seed_everything(42)
    model = build_model("dual_spectral_bands", n_classes, n_samples, fs)
    model.frontend.scalogram = FastHannRows(model.frontend.scalogram.freqs, n_samples, fs)
    return model


if __name__ == "__main__":
    run.MODEL_LABELS = {"fhscst": "FHSCST + spectral RepVGG"}
    run.build_model = build
    run.main()
