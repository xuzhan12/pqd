# Matched 2.4-second direct classifiers at 20 dB

All seven comparators predict one of 26 labels from the same 15,360 observed samples at 6,400 Hz. The archived complete staged classifier is evaluated on exactly the same labels. The official test was inspected in historical development of the staged method. Three previously defined independent waveform/noise seeds assess same-generator replication. This experiment does not compare published headline accuracies or field performance.

## Reproduce

From the repository root, using the original checkpoint/data project as PROJECT and a new local CACHE directory:

    python -m snr_benchmark.matched_classifiers --project PROJECT --cache CACHE
    python -m snr_benchmark.matched_classifiers --project PROJECT --cache CACHE --models lda forest svm
    python -m snr_benchmark.matched_classifiers --project PROJECT --cache CACHE --models bigru transformer dscnn dual_repvgg
    python experiments/matched_24s_classifiers/report.py --project PROJECT --cache CACHE

Requires NumPy, PyTorch with CUDA, scikit-learn, joblib, matplotlib and threadpoolctl. Model states, generated features and individual prediction arrays are produced locally and excluded by the repository's size conventions. The committed reports include model selections, learning histories, data hashes, per-class transitions, seed-level comparisons and software versions.

## Data and methods

The experiment uses 23,400 training, 7,800 validation and 7,800 official test records. Fresh sets use seeds 9448701 through 9448703 (7,800 each). Long records extend the same generated event continuously. Every official noisy first block is checked against the project loader. The three official splits use independent latent and block-noise draws. Feature normalization uses training data only. A separate validation split selects epochs and classical hyperparameters. A single training seed (42) is used; the three replication seeds change evaluation examples, not learned weights.

The shared deterministic frontend gives a 39-by-22 matrix (35 spectral bands and 4 waveform statistics per frame). Ten initial fundamental periods (128 samples each) resolve the event; eleven subsequent 0.2 s frames describe steady behavior, and one 2.2 s tail frame supplies long-range spectral resolution. For each frame, a periodic Hann taper, at least 2,048 FFT points and within-band peak amplitudes are used. Appended features are waveform RMS, absolute peak, peak first difference and RMS first difference. Logarithms are taken after flooring at 1e-7. Frequency ranges are explicit in the source and include the known disturbance bands. These baselines do not take the full model's logits, corrected tags or FHSCST scores as inputs.

LDA (shrinkage .01 or .1), RBF-SVM (C=2 or 8, gamma=scale), and random forest (180 trees, minimum leaf size 1 or 3) use summary features: minimum, maximum, mean and standard deviation over initial frames, mean and standard deviation over subsequent frames, and all tail features. Each candidate is trained using the training set. Parameter choice uses validation accuracy. GPU preprocessing is shared; the estimators use CPU scikit-learn.

Neural models use the full ordered matrix. BiGRU uses 48 units per direction and mean/max pooling. Transformer uses 2 layers, 4 attention heads, width 48, a 96-wide feedforward layer and learned frame positions. The 2D-DSCNN reuses the project's VGG-style 2-D convolution, pooling and classification blocks; Dual RepVGG reuses the project's 1-D low-band and 2-D high-band convolution branches, attention fusion and low-branch auxiliary loss. Frequencies below 130 Hz go to the 1-D branch; higher rows and the four time-domain statistics go to the 2-D branch. Both are adapted to this long-record representation, rather than taking the short benchmark's Morlet frontend or weights. All four train from scratch, batch size 256, AdamW, LR 0.001, decay 0.0003, up to 40 epochs, early stopping after 9 epochs without validation-accuracy improvement. No test-time tuning. This training budget applies to the four new networks; the existing full system has its own documented training and validation pipeline.


Full-waveform verification: run snr_benchmark.verify_matched_waveforms with the repository on PYTHONPATH and the original data/checkpoint project as the working directory (or run from a checkout containing the original data). It computes reference SHA-256 values via paired_fhscst.records for the test set and all three replication sets and checks equality with the streamed feature-generation hashes. The plot selects the six classes with the lowest average pooled recall across the seven direct classifiers; the staged classifier is excluded from this selection. Per-class data for all 26 classes are in paired_classes.csv.
