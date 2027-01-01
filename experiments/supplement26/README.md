# Supplementary experiments on 26 synthetic PQD classes

Run from this checkout with PQD_ROOT set to the local checkpoint project, including data/ieee1159_26_seed42 and the frozen experiments. Python modules use this working directory for original inputs. Generated tables are under experiments/supplement26 in this checkout. The existing repository exclusions apply to weights and arrays.

    python -m snr_benchmark.supplement_base
    python -m snr_benchmark.supplement_signal
    python -m snr_benchmark.supplement_figures
    python -m snr_benchmark.supplement_network
    python -m snr_benchmark.supplement_cost

Baseline: archived test split, seed 42, 20 dB. The initial short-window and final system checks reproduce 7026 and 7773 correct out of 7800. Training history C1 comes from the 79 archived epochs, with no per-epoch validation loss stored.

S1: first eligible test example per class 0,5,9,15,16. Suffix 4 or 12 denotes total 0.2 s blocks including the excluded onset block. Maps show 20-350 Hz on the tail DFT grid at 50 ms steps, circular convolution, excluding the first and last 100 ms of support outside the frame centers. The final panel shows six local analysis rows before coherent fusion. Sparse gaps are uncomputed. The FHSCST adaptation uses five 5-point smoothing passes and a 0.007 peak cut, periodic Hann lengths doubled from 65/160 for 6400 Hz, project band boundary 130-400 Hz. This is an adapted transform comparison, not the paper's original classifier. STFT uses a 1280-sample Hann. Analytic Morlet uses omega0=6. Standard S uses Gaussian sigma=1/f. Each passes a unit 175 Hz amplitude check.

S2: same clean records and base noise across SNR. Reuse seed-42 block noise at 20 dB; scale the float32 noise difference for other levels. Calibration is per method, task and length on validation negatives at 20 dB (higher 99th percentile, strict greater-than). Test uses fixed thresholds. The four raw methods use time-averaged local magnitudes, maximum paired RMS over symmetric grid offsets 5-20 Hz and max of four tone rows. Raw FHSCST requires a retained row at that bin. Residual_Hann and Proposed use project paired magnitude and phase-coherent statistics, respectively, with identical tone scores. Differences span preprocessing and decision statistics. Do not attribute them to transforms alone. freq=0 denotes joint tests; other rows use positive strata, joint detection, correct localization and single-row negative counts. Do not add false positives across frequencies. Summary contains 95% Wilson intervals in percent.

C2: four no-auxiliary groups A low, B high, C equal averaging and D attention. Seeds 42/43/44 affect training only, fixed split and 20 dB noise. Use original recipe, best validation accuracy, train with FP32 and cap CUDA allocator at 83% to avoid Windows shared memory spill. The initial uncapped trial was discarded. Archive per-epoch validation loss only in new runs. Aggregate standard deviations are sample SD across training seeds.

C3: unmerged FP32, batch one, synchronize each call, 50 warmup calls and three repeats on fixed 1000 test records. A-D classify precomputed GPU features using seed 42. Short includes host input, preprocessing and label return. Full includes frozen physical logic, input transfer and model-side file reads. Operations count only convolution and dense multiply-accumulates. No full pipeline MAC estimate. Times exclude acquisition. See C3_env for batch-one consistency. 

After C3 run python -m snr_benchmark.supplement_fresh and python -m snr_benchmark.supplement_roc. Seed 8251037 is shared by the 12 locked checkpoints and frozen full system. ROC diagnostics are descriptive test-set summaries and do not set the operating thresholds. The SciPy installation reported a NumPy version compatibility warning; the classification counts and macro-F1 are checked separately by confusion counts.

Final run: 12/12 trainings complete. Three-run test accuracy mean (sample SD), percentage points: A 67.95 (0.60), B 68.12 (0.52), C 89.88 (0.44), D 89.82 (0.35). Attention changes the number correct by -10, -17, +12 relative to equal fusion. The original frozen system achieved 7770/7800 on the newly generated 20 dB sample. C3 repeated-round median P50/P95 for the frozen pipeline was 75.24/377.25 ms excluding waveform acquisition. One-at-a-time predictions matched archived batch labels for all 1000 sampled records.
