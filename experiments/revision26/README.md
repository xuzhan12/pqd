# Paired 26-class thesis revision experiments

Run from repository root (base 3644877) with PQD_ROOT pointing to the original 26-class project containing frozen checkpoint files, validation threshold metadata and paired_fhscst_controls26_20db NPZs. Use a fresh output folder for a new run. Python and GPU versions plus SHA256 fingerprints are in results.json. Data generator: data/generate_ieee1159_26.py. No retraining. This is a sensitivity study, not new model selection.

    $env:MKL_THREADING_LAYER='SEQUENTIAL'
    $env:OMP_NUM_THREADS='1'
    python -m snr_benchmark.revision26
    python -m snr_benchmark.revision26_pairs

Status completed. Initial run restarted with sequential MKL because of conflicting OpenMP runtimes. Tensor output support for DSCNN added after validation. Existing val and frequency rows retained; all test and audit comparisons use identical frozen heads and decision thresholds except the explicit global long-window threshold multiplier and method-specific previously validated score thresholds. SciPy reports a NumPy version warning in a transitive import. Nominal predictions checked sample by sample against frozen arrays on test.

Frequency keys use 60 examples/class with paired draws (8312407). Values: fixed and aligned metrics [correct, macro F1, false AM classes, negatives], MAE in Hz, gained/lost/exact two-sided McNemar p, data hash. Linear interpolation of tail only for long row extraction. Boundary values clamped. Dataset has constant fundamental per record.
Split keys use 300 examples/class. val/test use seed 42; new splits 7310401-3. base is original full classifier. direct, peak_magnitude, paired_magnitude use stored incoming labels before the same terminal checks. DSCNN is a plug-in replacement, not joint retraining. 0.8,1.2 are threshold multipliers. Pair rows: threshold, n per true class, hits, false positives, hits at lower/higher threshold, false positives there, gains/losses before terminal rules for records of these two true classes, negative percentiles 50/95 and positive 5/50. Paired.json reports pooled correct/gain/loss/raw p versus base, and independent oscillation extra check gain/loss on validation/test.
