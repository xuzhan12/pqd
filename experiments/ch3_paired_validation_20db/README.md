# Chapter 3 paired validation at 20 dB

Run from the repository root with the original clean 26-class dataset.

    python -m snr_benchmark.ch3_paired_validation --data data/ieee1159_26_seed42
    python experiments/ch3_paired_validation_20db/plot_factorial.py

The GPU, package versions, clean file checksums and seeds are in metadata.json. Total acquisition lengths are 0.8, 1.6 and 2.4 s. The initial event block of 0.2 s is excluded in all signal processing. No classifier is trained or updated.

* fidelity.csv uses 320 paired injections per background and length, generated with NumPy seed 270314. Each pair shares background, noise, and phase. Noise is scaled to the background power per 0.2 s block. The paired difference isolates the injected component. Each tone level is drawn in [0.005,0.019], AM depth in [0.01,0.06] and modulation rate in [5,20] Hz. Background line powers are squared peak projection amplitude divided by two. Retention is the ratio of the projected amplitudes of the isolated component after and before folding. Off-grid sidebands can exhibit small finite-window interference. Near-zero synchronous projections describe numerical cancellation under exact 50 Hz.
* tones.csv uses the original validation/test records for classes 0, 4, 9 and 16. Per duration, one threshold is the higher empirical 99th percentile of the maximum of four row scores on the 600 pooled validation negatives. A strict exceedance is positive. Positive records are grouped by injected frequency read from their clean first block for scoring only. detected counts any positive decision, identified additionally requires the correct largest row. row_fp counts threshold crossings of one row. scan_fp counts records crossing any row; the same 300 negative records are reused across rows within each background. Do not sum scan_fp across frequencies.
* factorial.csv uses the original classes 0, 4, 5 and 15, with 600 positive and 600 negative records in each split. All four arms use the same AM magnitude statistic, Hann self-convolution window, frame grid, raw-waveform power reference and raw spectral peak mask. Only template subtraction and using the peak mask vary. Each arm/length has its own validation-calibrated threshold under the same 1% rule. These are detection results, not 26-way classification scores.
