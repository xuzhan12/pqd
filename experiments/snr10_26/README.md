# Frozen 26-class PQD evaluation at 10 dB

Completed on 2027-01-03. The 20 dB reference is a replay. No training or test-label tuning. Source baseline 52320bd7eb09940e61be3d5e7e31fe899ccec182. Run from this repository root with PQD_ROOT pointing to the checkpoint project (data and frozen experiment paths in environment.json). The archived environment produced the existing SciPy 1.13.0 warning about NumPy 2.3.1. The 20 dB controls passed.

```
python -u -m snr_benchmark.snr10_class
python -u -m snr_benchmark.snr10_signal
python -u -m snr_benchmark.snr10_audit
```

Uses the same assignment of 300 records per class, latent waveform seed 42 (child 2 for test, child 1 for validation), and 6,400 Hz / 50 Hz signals. White Gaussian noise is calibrated separately per 1,280-sample block using the clean block mean power. Model weights, normalization, physical score noise model, decision rules and candidate frequencies stay fixed at the archived 20 dB settings.

## Classification

Noise seeds are SeedSequence([42,2,10*db]) and 11 spawned children in chronological order. Same underlying events across SNRs, different Gaussian draws. Each test prefix matches the dataset loader. The 20 dB final predictions match all archived labels and predictions individually. Both conditions are simulations using the benchmark test events (not the three independent test draws). Confusion files contain nonzero counts only. The pooled power check gives 9.99939 and 20.00007 dB. Macro F1 averages the 26 class F1 scores.

| dB | 0.2 s network | 0.8 s | 2.4 s before terminal rules | Final correct / 7800 | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 1953 | 2390 | 2390 | 2533 | 32.4744% | 23.1860% |
| 20 | 7026 | 7729 | 7767 | 7773 | 99.6538% | 99.6537% |

At 10 dB, 245 of 300 normal records were classified as impulsive transients. 1154 intermediate labels reached the union of long-window candidate groups. The long-window output was identical to the intermediate prediction vector, before the terminal oscillation and notch decisions. This is a stress test of the frozen pipeline, not a result for a network trained at 10 dB.

## Component detection

Replays supplement26 S2. Use seed [42,split,200] and 11 children. Multiply the float32 difference of noisy and clean signals by sqrt(10) for 10 dB. Use labels 0 and 4 for 600 negatives, 5 and 15 for 600 AM positives, 9 and 16 for 600 tone positives. Exclude the initial 0.2 s. For each method, duration and task the threshold is the higher empirical 99th percentile of the 20 dB validation negatives, with strict greater-than decisions. All 24 test TP/FP pairs at 20 dB reproduced the archived S2 summary. At 10 dB, proposed AM hit/false counts were 600/600 for both durations. Tone counts were 595/562 and 600/562. High sensitivity here coincides with extensive false alarms.

Raw arrays and weights are excluded under the project rules. Hashes, confusion matrices, thresholds and measured counts accompany the code. The separate post hoc component-only diagnostic is in ../snr10_calibration26.
