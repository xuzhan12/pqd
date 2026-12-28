"""Model registry of the SNR benchmark: the dual-branch model and two controls."""
from models.dual_repvgg import DualBranchRepVGG, DualBranchRepVGG2D, DualBranchRepVGGSpectral
from models.dscnn2d import DSCNN2D
from models.repvgg_standard import StandardRepVGG1D
from models.scalogram import ScalogramSplit, band_omega0

from snr_benchmark import MODEL_LABELS  # noqa: F401  (re-exported for the runner)

# The project's established low/high boundary; the same scalogram feeds the 2-D control,
# so the scalogram-input variants versus dscnn isolate the architecture.
SPLIT_HZ = 400.0
# Just above the fundamental: its rows keep the 1-D LF blocks, the rest goes to the 2-D HF blocks.
ENVELOPE_SPLIT_HZ = 130.0
# The stationary tones of this dataset (150/250 Hz harmonics, 175-325 Hz interharmonics)
# lie between the split and this bound; their rows get a narrower Morlet wavelet.
TONE_BAND_HZ = (ENVELOPE_SPLIT_HZ, 400.0)
TONE_BAND_OMEGA0 = 32.0
# The same fundamental carries the 5-20 Hz amplitude modulation of flicker; its rows
# get a narrower wavelet that keeps the modulation instead of averaging it away.
ENVELOPE_OMEGA0 = 3.0
# Ablations on the scalogram input: model class, time-pooling bins, row split, shared stem.
VARIANTS = {
    'dual_scalogram': dict(model=DualBranchRepVGG, pool_size=4, split_hz=SPLIT_HZ),
    'dual_scalogram_global': dict(model=DualBranchRepVGG, pool_size=1, split_hz=SPLIT_HZ),
    'dual_scalogram_full': dict(model=DualBranchRepVGG, pool_size=1, split_hz=None),
    'dual_scalogram_stem': dict(model=DualBranchRepVGG, pool_size=1, split_hz=SPLIT_HZ, stem_channels=16),
    'dual_scalogram2d': dict(model=DualBranchRepVGG2D, pool_size=1, split_hz=SPLIT_HZ),
    'dual_spectral': dict(model=DualBranchRepVGGSpectral, pool_size=1, split_hz=ENVELOPE_SPLIT_HZ),
    'dual_spectral_noaux': dict(model=DualBranchRepVGGSpectral, pool_size=1, split_hz=ENVELOPE_SPLIT_HZ,
                                high_auxiliary=False),
    'dual_spectral_toneband': dict(model=DualBranchRepVGGSpectral, pool_size=1, split_hz=ENVELOPE_SPLIT_HZ,
                                   high_auxiliary=False,
                                   frontend_kwargs=dict(tone_band_hz=TONE_BAND_HZ,
                                                        tone_band_omega0=TONE_BAND_OMEGA0)),
    'dual_spectral_bands': dict(model=DualBranchRepVGGSpectral, pool_size=1, split_hz=ENVELOPE_SPLIT_HZ,
                                high_auxiliary=False,
                                frontend_kwargs=dict(tone_band_hz=TONE_BAND_HZ, tone_band_omega0=TONE_BAND_OMEGA0,
                                                     envelope_omega0=ENVELOPE_OMEGA0)),
    'dual_scalogram_contrast': dict(model=DualBranchRepVGG, pool_size=1, split_hz=SPLIT_HZ,
                                    frontend_kwargs=dict(contrast=True)),
    # The project's VMD study switched the HF branch's auxiliary classifier off; after a
    # frequency split the high rows cannot carry all 26 classes on their own.
    'dual_scalogram_noaux': dict(model=DualBranchRepVGG, pool_size=4, split_hz=SPLIT_HZ,
                                 high_auxiliary=False),
    'dual_scalogram_global_noaux': dict(model=DualBranchRepVGG, pool_size=1, split_hz=SPLIT_HZ,
                                        high_auxiliary=False),
}


def build_model(name, n_classes, n_samples=1280, fs=6400.0):
    if name == 'dual':
        return DualBranchRepVGG(feat_dim=192, n_classes=n_classes, dropout=0.25, high_auxiliary=True)
    if name in VARIANTS:
        config = dict(VARIANTS[name])
        model_class = config.pop('model')
        frontend = ScalogramSplit(n_samples=n_samples, fs=fs, split_hz=config.pop('split_hz'),
                                  **config.pop('frontend_kwargs', {}))
        return model_class(feat_dim=192, n_classes=n_classes, dropout=0.25,
                           high_auxiliary=config.pop('high_auxiliary', True), frontend=frontend, **config)
    if name == 'repvgg':
        return StandardRepVGG1D(n_classes)
    if name == 'dscnn':
        return DSCNN2D(n_classes, n_samples=n_samples, fs=fs)
    if name == 'dscnn_toneband':
        # The control on the challenger's front-end: shows what the wider wavelet is worth alone.
        return DSCNN2D(n_classes, n_samples=n_samples, fs=fs,
                       omega0=band_omega0(band_hz=TONE_BAND_HZ, omega0=TONE_BAND_OMEGA0))
    if name == 'dscnn_bands':
        return DSCNN2D(n_classes, n_samples=n_samples, fs=fs,
                       omega0=band_omega0(band_hz=TONE_BAND_HZ, omega0=TONE_BAND_OMEGA0,
                                          envelope_hz=ENVELOPE_SPLIT_HZ, envelope_omega0=ENVELOPE_OMEGA0))
    raise ValueError(f'Unknown model {name!r}')
