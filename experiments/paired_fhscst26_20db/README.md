# Paired frequency rows for 20 dB PQD classification

The frozen RepVGG system uses its original first 0.8 s. An added sparse FHSCST-derived detector analyzes the post-event steady waveform from 0.2 s through the selected end time. Selection among 0.8, 1.6 and 2.4 s and all class-pair thresholds used the validation split. The decision to use the paired complex mode and the three blind seeds was specified in the experiment driver. Every waveform has a 6,400 Hz sample rate. The transient branch reads 0.2 s. The long record is generated from the same event parameters, with independent 20 dB Gaussian noise calibrated per 0.2 s block. This changes acquisition latency and assumes the weak cue persists.

The added detector removes the half-cycle synchronous template and calculates local complex coefficients with a self-convolved Hann window (1,280 samples, hop 320). It retains 40/60 Hz rows around a nominal 50 Hz carrier, scans modulation offsets of 5-20 Hz using their time evolution, and aligns upper/lower coefficients to estimated carrier phase. Four fixed interharmonic rows use known frequencies from the dataset. Overlap-adjusted energies feed frozen class-pair decisions. This is a sparse, targeted FHSCST modification. The peak-gated control uses the project smoothing/peak criterion, with matched downstream decisions, and is a component ablation. It is not a reproduction of the published random-forest classifier. The magnitude ablation removes cross-sideband phase combination but still integrates each row coherently across time.

| Total input duration | Official test correct / 7,800 | New seeds combined / 23,400 |
|---|---:|---:|
| 0.8 s | 7,729 (99.09%) | 23,175 (99.04%) |
| 1.6 s | 7,755 (99.42%) | 23,217 (99.22%) |
| 2.4 s, selected | 7,767 (99.58%) | 23,256 (99.38%) |

The three selected-model blind results are 7,757, 7,754 and 7,745 out of 7,800. The third is 99.2949%, below the 99.3% target. The approximate pooled Wilson 95% interval is 99.28-99.48% under a binomial sampling model. The official split had been inspected during earlier model development. Blind seeds test new synthetic draws from the same distribution. The 0.8 s validation gate retained the existing decisions for every candidate pair.

| Matched 2.4 s variant | Official test | Blind pooled |
|---|---:|---:|
| Peak-gated magnitude control | 99.38% | 99.28% |
| Paired row magnitudes | 99.62% | 99.41% |
| Paired complex FHSCST | 99.58% | 99.38% |
| Rectangular-window complex control | 99.46% | 99.32% |
| Direct coherent likelihood (no new FHSCST branch) | 99.62% | 99.45% |

Relative to peak gating, the complex method corrected 40 blind errors and introduced 15. Relative to direct coherent likelihood it corrected 2 and introduced 17. These outcomes support improved performance over peak gating on this distribution. They do not establish superiority over direct coherent detection or a distinct benefit from cross-sideband phase fusion.

## Reproduction

Run from the project root with CUDA PyTorch, the existing clean benchmark and the checkpoints loaded by nested_context.frozen_short.

1. Run python -m snr_benchmark.paired_fhscst for selection and the predeclared GPU audit.
2. Run python -m snr_benchmark.paired_fhscst_controls for the same-window likelihood control and paired predictions.
3. Use snr_benchmark.paired_fhscst_inference.predict(waveforms, evaluate, bases) for label-free inference. Initialize evaluate with nested_context.frozen_short() and bases with notch_harmonic.bank(). The selected model needs 15,360 samples per waveform.

Detailed counts and frozen thresholds are in metrics.json and the sibling paired_fhscst_controls26_20db/metrics.json.
