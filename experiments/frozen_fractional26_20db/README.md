# Frozen sub-sample transient detector at 20 dB

The 26-class synthetic benchmark, event parameters, per-block noise convention, 2.4 s acquisition and 0.2 s transient window were retained. Thresholds were selected on validation. The transient model combines a posterior over sag edges with a fractional onset quadrature and marginalizes the decay, frequency and amplitude of a damped sinusoid. A separate steady harmonic test resolves the predicted swell/notching pair using the 0.2-2.4 s continuation. A further candidate that estimated the steady carrier from outside the transient failed to improve validation and was rejected before test.

| Split | Correct | Total |
|---|---:|---:|
| Validation (used for selection) | 7780 | 7800 |
| Official test, raw waveform replay | 7773 | 7800 |
| Fresh 9448701 | 7765 | 7800 |
| Fresh 9448702 | 7764 | 7800 |
| Fresh 9448703 | 7769 | 7800 |
| Three fresh sets pooled | 23298 | 23400 |

The original paired FHSCST scored 7767/7800 on the official test and 23283/23400 on these same fresh waveforms. Replaying the frozen inference without labels reproduced the official predictions sample for sample. An accuracy of at least 99.7% on 7800 observations requires at least 7777 correct. The official test was inspected during historical development. The fresh sets measure same-generator generalization rather than field performance.

In the baseline validation replay all 17 misses among the three transient-positive classes were in the lowest amplitude interval [0.15,0.25); 13 had decay times below 2 ms. The generator parameters used for this diagnostic were not supplied to the classifier.

## Distributional overlap

Three disjoint, equally represented class pairs (0/6, 1/13, 18/23) differ by a short transient. An optimistic observer is told the relevant pair and nuisance background parameters. In the normal pair it retains only within-cell offsets of onset-generating uniforms; for sag pairs it receives coarse edge information and within-cell offsets but not the remaining edge indices. Continuous uniform frequency, amplitude and decay are represented conditionally by revealing random grid offsets and hiding discrete indices. Under this side information the pair risk is half the H0 expectation of the smaller of one and the conditional likelihood ratio. Summing the three pair risks weighted by 2/26 gives an optimistic population error floor under the Gaussian generator. The independent replication estimated 0.3052% (Monte Carlo SE 0.00175 percentage points); the corresponding approximate one-sided upper accuracy bound was 99.6977%. This is a simulation-based population statement, not a bound on every realized finite test set. No risk estimate or true latent parameter is used in inference.

## Reproducibility

With the existing CUDA environment, benchmark data and upstream checkpoints, run python -m snr_benchmark.fractional_onset, then python -m snr_benchmark.steady_notch, then python -m snr_benchmark.frozen_fractional. The optional overlap study is independent of classification; run python -m snr_benchmark.transient_overlap_replication. Counts and the per-pair thresholds are in metrics.json.
