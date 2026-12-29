# Frozen 26-class PQD experiment at 20 dB

The classifier combines the trained dual-spectral-band RepVGG with coherent AM sideband and interharmonic evidence over 0.8 s. Transient inference uses only the first 0.2 s. RMS-event compensation and a distribution over possible event midpoints help classify compound disturbances.

Run `python -m snr_benchmark.frozen_context` from the project root with CUDA PyTorch and the existing trained baseline and correction-head checkpoints referenced by `nested_context.frozen_short`. The saved midpoint test predictions are required for the replay assertion. Inference takes waveforms and frozen model parameters only. The generator uses 6,400 Hz sampling and independent Gaussian noise based on each 0.2 s block's clean power. Extended records are simulated continuous signals from the same event parameters. For the official test, their first 0.2 s matches the original noisy data sample for sample.

| Evaluation | Correct | Samples | Accuracy |
| --- | ---: | ---: | ---: |
| Validation used for selection | 7,745 | 7,800 | 99.29% |
| Official test, replay checked sample by sample | 7,729 | 7,800 | 99.09% |
| Earlier diagnostic seed 20270103 | 7,714 | 7,800 | 98.90% |
| Frozen audit seed 4301801 | 7,721 | 7,800 | 98.99% |
| Frozen audit seed 4301802 | 7,727 | 7,800 | 99.06% |
| Frozen audit seed 4301803 | 7,727 | 7,800 | 99.06% |
| Three frozen audits pooled | 23,175 | 23,400 | 99.04% |

Each split has 300 records per class. The official test was examined during development. The three new seed values were fixed in the replay script before their scores were inspected. All runs use the same synthetic distribution. The 0.8 s observation changes the available information and acquisition latency. The previous official-test configuration with short AM and long interharmonic evidence correctly classified 7,571 samples. The final configuration corrected 162 errors and introduced 4.
