"""SNR-robustness benchmark on the IEEE 1159 26-class dataset (ieee1159_26_seed42)."""

# CLI keys and table labels, in column order.  Kept here so the summary needs no PyTorch.
MODEL_LABELS = {
    'dual_spectral_noaux': 'DualBranchRepVGG (1-D LF + 2-D HF, no HF aux loss)',
    'dual_spectral_toneband': 'DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss)',
    'dual_spectral_bands': 'DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss)',
    'repvgg': 'RepVGG-A0',
    'dscnn': '2D-DSCNN',
    'dscnn_toneband': '2D-DSCNN (tone band)',
    'dscnn_bands': '2D-DSCNN (tone + envelope bands)',
    'dual': 'DualBranchRepVGG (raw input)',
    'dual_scalogram_noaux': 'DualBranchRepVGG (scalogram, 1-D branches, no HF aux loss)',
    'dual_scalogram': 'DualBranchRepVGG (scalogram input)',
    'dual_scalogram_global': 'DualBranchRepVGG (scalogram, global pool)',
    'dual_scalogram_global_noaux': 'DualBranchRepVGG (scalogram, global pool, no HF aux loss)',
    'dual_scalogram_full': 'DualBranchRepVGG (full scalogram, global pool)',
    'dual_scalogram_contrast': 'DualBranchRepVGG (scalogram + peak contrast)',
    'dual_scalogram_stem': 'DualBranchRepVGG (scalogram, shared stem)',
    'dual_spectral': 'DualBranchRepVGG (scalogram, 1-D LF + 2-D HF)',
    'dual_scalogram2d': 'DualBranchRepVGG (scalogram, 2-D blocks)',
}
# DualBranchRepVGG configurations a condition may choose from.  Every condition trains
# its own model, so each takes the candidate with the best validation accuracy; the
# test split plays no part in that choice.
CHALLENGERS = ('dual_spectral_toneband', 'dual_spectral_bands')
# The one configuration every condition was run with, for a like-for-like table.
CHALLENGER = CHALLENGERS[0]
CONTROLS = ('repvgg', 'dscnn')
# Test accuracy each condition asks for.  99% at 20 dB is out of reach for any
# classifier: the interharmonic tone pairs alone force about 150 mistakes
# (snr_benchmark/tone_bound.py), so that condition asks for 90%.
TARGETS = {'clean': 0.99, '40dB': 0.99, '30dB': 0.99, '20dB': 0.90}
