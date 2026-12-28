"""How far the noise lets the weak-cue classes go.

``interharmonics`` differs from ``normal`` only by a tone of 0.005-0.019 at one
of four known frequencies, and ``harmonics+interharmonics`` differs from
``harmonics`` by the same tone.  In white noise the periodogram bins outside
those four are independent of the hypothesis, so the Bayes test for such a pair
is a function of the four complex bin values only, and with the amplitude, phase
and frequency priors of the generator known, its error rate follows by Monte Carlo.

``voltage_fluctuation`` differs from ``normal`` only by a 5-20 Hz amplitude
modulation of the 50 Hz carrier of depth 0.01-0.06, i.e. by two sidebands whose
shapes follow from the record length; its Bayes test is computed the same way.

No classifier can do better on these pairs, and the three bounds add up although
they share the normal samples.  A 26-class test accuracy of 99% or 98% leaves
room for far fewer errors than that at 20 dB.  The script also reports a plain
periodogram detector at the sideband bins as a reference, which is not a bound.

    python -m snr_benchmark.tone_bound
    python -m snr_benchmark.tone_bound --conditions 20dB
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import i0e, logsumexp

from snr_benchmark import data

TONE_FREQS = (175.0, 225.0, 275.0, 325.0)
TONE_AMPLITUDES = (0.005, 0.019)
TONE_PAIRS = (('normal', 'interharmonics'), ('harmonics', 'harmonics+interharmonics'))
# voltage_fluctuation: depth and modulation frequency of the generator.
FLICKER_DEPTH = (0.01, 0.06)
# Carrier at 50 Hz +/- (5..20) Hz of modulation, on the 5 Hz bins of a 0.2 s record.
FLICKER_FREQS = (30.0, 35.0, 40.0, 45.0, 55.0, 60.0, 65.0, 70.0)
FLICKER_PAIR = ('normal', 'voltage_fluctuation')


def tone_log_ratio(magnitude, s2, n_samples, amplitudes):
    """Log likelihood ratio of "a tone of ``amplitudes`` sits in one of four bins" over "no tone".

    ``magnitude`` is [samples, 4]; every bin is Rician under the hypothesis and
    Rayleigh without it, and the tone's bin is uniform.
    """
    mu = amplitudes * n_samples / 2
    x = mu[None, :, None] * magnitude[:, None, :] / s2  # [samples, amplitudes, bins]
    per_bin = logsumexp(-mu[None, :, None] ** 2 / (2 * s2) + x + np.log(i0e(x)), axis=1) - np.log(len(amplitudes))
    return logsumexp(per_bin, axis=1) - np.log(magnitude.shape[1])


def tone_pair_errors(snr_db, amplitudes=None, n_samples=1280, trials=1_500_000, chunk=150_000, seed=0):
    """False-alarm rate and per-amplitude miss rates of the Bayes test for a tone pair.

    The noise is white at the per-sample SNR of a unit sine; the tone's phase and
    bin are uniform.  ``miss`` is indexed by ``grid``: ``amplitudes``, or by default
    56 values across the generator's range (the miss rate is strongly curved near
    the smallest amplitude, so a coarse grid overstates the prior-averaged error).
    """
    sigma2 = 0.5 / 10 ** (snr_db / 10)
    s2 = n_samples * sigma2 / 2  # variance of the real and the imaginary part of a noise bin
    grid = np.linspace(*TONE_AMPLITUDES, 56) if amplitudes is None else np.asarray(amplitudes, dtype=float)
    rng = np.random.default_rng(seed)
    false, misses, counts, done = 0, np.zeros(len(grid)), np.zeros(len(grid)), 0
    while done < trials:
        chunk = min(chunk, trials - done)
        noise = np.sqrt(s2) * (rng.standard_normal((chunk, 4)) + 1j * rng.standard_normal((chunk, 4)))
        false += int((tone_log_ratio(np.abs(noise), s2, n_samples, grid) > 0).sum())
        index = np.arange(chunk) % len(grid)  # every amplitude gets about the same number of trials
        signal = np.zeros_like(noise)
        signal[np.arange(chunk), rng.integers(4, size=chunk)] = (
            grid[index] * n_samples / 2 * np.exp(1j * rng.uniform(0, 2 * np.pi, chunk)))
        missed = tone_log_ratio(np.abs(noise + signal), s2, n_samples, grid) <= 0
        misses += np.bincount(index, weights=missed, minlength=len(grid))
        counts += np.bincount(index, minlength=len(grid))
        done += chunk
    return dict(p_false=false / trials, grid=grid, miss=misses / counts)


def sideband_vectors(modulation=np.arange(5.0, 20.01, 0.25), n_samples=1280, fs=6400.0, carrier=50.0):
    """DFT of the two sidebands of a unit-depth amplitude modulation of ``carrier``.

    ``voltage_fluctuation`` multiplies the carrier by 1 + d sin(2 pi f t + phi); at
    d = 1 that is the pair 0.5 cos(2 pi (f_c - f) t) and -0.5 cos(2 pi (f_c + f) t).
    The carrier's own bin is left out: it is the same under both hypotheses.
    """
    t = np.arange(n_samples) / fs
    lower = np.fft.rfft(0.5 * np.cos(2 * np.pi * (carrier - modulation)[:, None] * t), axis=-1)
    upper = np.fft.rfft(-0.5 * np.cos(2 * np.pi * (carrier + modulation)[:, None] * t), axis=-1)
    keep = [k for k in range(2, 19) if k != int(round(carrier * n_samples / fs))]
    return lower[:, keep], upper[:, keep]


def flicker_log_ratio(x, lower, upper, depths, s2):
    """Log likelihood ratio of flicker over no flicker for periodogram values ``x``.

    ``x`` is [samples, bins] and ``lower``/``upper`` are [modulation, bins] from
    ``sideband_vectors``.  Modulation frequency and depth are uniform on their grids,
    and the two sidebands' phases are independent and uniform, as they are for
    uniform carrier and modulation phases.
    """

    def log_i0(z):
        return z + np.log(i0e(z))

    scale = depths[None, None, :] / s2
    a = np.abs(x @ lower.conj().T)[:, :, None] * scale  # [samples, modulation, depth]
    b = np.abs(x @ upper.conj().T)[:, :, None] * scale
    power = (np.abs(lower) ** 2 + np.abs(upper) ** 2).sum(axis=1)  # [modulation]
    hypotheses = -depths[None, None, :] ** 2 * power[:, None] / (2 * s2) + log_i0(a) + log_i0(b)
    flat = hypotheses.reshape(len(x), -1)
    return logsumexp(flat, axis=1) - np.log(flat.shape[1])


def flicker_pair_error(snr_db, trials=600_000, chunk=5_000, seed=0):
    """False-alarm and miss rates of the Bayes test for flicker against a clean carrier.

    Modulation frequency and depth are uniform on the generator's ranges; the
    frequency enters the test only through a 0.25 Hz grid of sideband shapes.
    """
    n_samples = 1280
    s2 = n_samples * (0.5 / 10 ** (snr_db / 10)) / 2
    lower, upper = sideband_vectors()
    modulation = np.arange(5.0, 20.01, 0.25)
    depths = np.linspace(*FLICKER_DEPTH, 21)
    rng = np.random.default_rng(seed)
    false, missed = 0, 0
    for start in range(0, trials, chunk):
        size = min(chunk, trials - start)
        noise = np.sqrt(s2) * (rng.standard_normal((size, lower.shape[1]))
                               + 1j * rng.standard_normal((size, lower.shape[1])))
        false += int((flicker_log_ratio(noise, lower, upper, depths, s2) > 0).sum())
        phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (size, 2)))
        index = rng.integers(len(modulation), size=size)  # one modulation frequency per record
        signal = rng.uniform(*FLICKER_DEPTH, size=size)[:, None] * (
            lower[index] * phase[:, :1] + upper[index] * phase[:, 1:])
        missed += int((flicker_log_ratio(noise + signal, lower, upper, depths, s2) <= 0).sum())
    return dict(p_false=false / trials, p_miss=missed / trials)


def pair_error_rate(bayes):
    """Error rate of a tone pair under the generator's uniform amplitude prior."""
    return 0.5 * (bayes['p_false'] + bayes['miss'].mean())


def expected_errors(bayes, tone_amplitudes, n_without):
    """Expected errors on a pair whose tone samples have the given amplitudes."""
    return n_without * bayes['p_false'] + np.interp(tone_amplitudes, bayes['grid'], bayes['miss']).sum()


def line_statistic(x, freqs, n_fft=1280, fs=6400.0):
    """Largest periodogram magnitude at the bins nearest to ``freqs``, per sample."""
    bins = sorted({int(round(freq * n_fft / fs)) for freq in freqs})
    return np.abs(np.fft.rfft(x, n=n_fft, axis=-1))[:, bins].max(axis=1)


def pair_errors(without, with_component, threshold):
    """Errors of "the component is present when the statistic exceeds the threshold"."""
    return int((without > threshold).sum()) + int((with_component <= threshold).sum())


def best_threshold(without, with_component):
    """Threshold with the fewest errors on these samples."""
    candidates = np.concatenate([without, with_component])
    return min(candidates, key=lambda t: (pair_errors(without, with_component, t), t))


def detector_errors(x_val, y_val, x_test, y_test, class_names, pair, freqs):
    """Test errors of the periodogram detector for ``pair``, threshold chosen on validation."""
    without, with_component = (class_names.index(name) for name in pair)
    rows = []
    for x, y in ((x_val, y_val), (x_test, y_test)):
        stat = line_statistic(x, freqs)
        rows.append((stat[y == without], stat[y == with_component]))
    threshold = best_threshold(*rows[0])
    return pair_errors(*rows[1], threshold)


def tone_bound(data_dir, condition, seed=42):
    """For one condition: per tone pair the Bayes floor and the detector's errors, the
    Bayes floor of the flicker pair, and their sum, errors no classifier can avoid."""
    class_names = json.loads((Path(data_dir) / 'dataset_stats.json').read_text(encoding='utf-8'))['class_names']
    x_val, y_val = data.noisy_split(data_dir, 'val', condition, seed)
    x_test, y_test = data.noisy_split(data_dir, 'test', condition, seed)
    x_clean, _ = data.load_split(data_dir, 'test')
    snr = None if condition == 'clean' else data.snr_db(condition)
    bayes = None if snr is None else tone_pair_errors(snr)
    pairs = {}
    for without, with_tone in TONE_PAIRS:
        # The clean record gives each test tone's amplitude: nothing else sits in those bins.
        amplitudes = 2 * line_statistic(x_clean[y_test == class_names.index(with_tone)], TONE_FREQS) / 1280
        pairs[f'{without} / {with_tone}'] = dict(
            expected=None if bayes is None else expected_errors(bayes, amplitudes, 300),
            detector=detector_errors(x_val, y_val, x_test, y_test, class_names, (without, with_tone), TONE_FREQS))
    # The three pairs are additive although they share the normal samples: mistaking a
    # normal record for one class excludes mistaking it for another.
    flicker = None if snr is None else 0.5 * sum(flicker_pair_error(snr).values())
    return dict(condition=condition, n_test=len(y_test), pairs=len(pairs),
                bayes_error=None if bayes is None else pair_error_rate(bayes), per_pair=pairs,
                flicker_bayes=flicker,
                floor=None if flicker is None else sum(row['expected'] for row in pairs.values()) + 600 * flicker,
                flicker_detector=detector_errors(x_val, y_val, x_test, y_test, class_names, FLICKER_PAIR,
                                                 FLICKER_FREQS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=data.DEFAULT_DATA_DIR)
    parser.add_argument('--conditions', nargs='+', default=data.CONDITIONS)
    args = parser.parse_args()
    for condition in args.conditions:
        row = tone_bound(args.data_dir, condition)
        print(f"{condition}: {row['n_test']} test samples, 99% allows {row['n_test'] // 100} errors, "
              f"98% allows {row['n_test'] * 0.02:.0f}")
        if row['bayes_error'] is not None:
            print(f"  Bayes test for a tone pair: error rate {100 * row['bayes_error']:.2f}% under the "
                  f"generator's amplitude prior, i.e. about {row['pairs'] * 600 * row['bayes_error']:.0f} "
                  f"unavoidable errors on the {row['pairs']} tone pairs")
        for pair, numbers in row['per_pair'].items():
            expected = '--' if numbers['expected'] is None else f"{numbers['expected']:.0f} expected"
            print(f"  {pair:52s} Bayes {expected}, periodogram detector {numbers['detector']}/600")
        if row['flicker_bayes'] is not None:
            print(f"  Bayes test for {' / '.join(FLICKER_PAIR)}: error rate "
                  f"{100 * row['flicker_bayes']:.2f}%, i.e. about {600 * row['flicker_bayes']:.0f} "
                  f"unavoidable errors")
            print(f"  -> on these three pairs alone any classifier misclassifies at least about "
                  f"{row['floor']:.0f} of the {row['n_test']} test samples")
        print(f"  periodogram detector at the sideband bins, {' / '.join(FLICKER_PAIR)}: "
              f"{row['flicker_detector']}/600 (reference, not a bound)")
