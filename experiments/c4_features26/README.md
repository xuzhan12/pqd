# C4: 20 dB feature visualization

Set PQD_ROOT to the local data and checkpoint project used for supplement26. Run these commands from the source checkout with OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1.

    python -m snr_benchmark.c4_features
    python -m snr_benchmark.c4_check
    python -m snr_benchmark.c4_plot

The original dual_spectral_bands checkpoint (seed 42, epoch 64) classifies 7026/7800 first 0.2 s records correctly. Input hash, test labels and predictions are checked against the archive. No training or selection. Features: 192-dimensional low/high branch outputs, weighted combination before fusion_fc, and the input to final_cls. The last two stages do not include the physical review. The final archived 2.4 s pipeline is used only for paired error counts.

Each panel is an independent sklearn Barnes-Hut t-SNE, PCA initialization, seed 42, Euclidean distance, perplexity 30, automatic learning rate and 1000 iterations. Class labels are used only for evaluation and coloring. Compare local neighborhoods, not the absolute positions or sizes of clusters across panels. GPU inference and exact 15-neighbor calculation use CUDA. Independent CPU 5/15/30-neighbor checks confirm the original-space result. Agreement is a descriptive fraction among other test samples, not accuracy. The environment issued a SciPy compatibility warning for NumPy 2.3.1; confirm the recorded versions in metadata.json. No inference of superiority over equal fusion is intended.

The plotted sample coordinates, feature arrays and illustrations can be regenerated locally. Class IDs in metadata follow the original 0-based ordering. Paired errors count only direct transitions between the two indicated classes, not all errors in that subset.
