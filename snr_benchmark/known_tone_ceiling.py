"""Optimistic population accuracy ceiling for the two disjoint interharmonic pairs."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import chndtr, i0e

from data.generate_ieee1159_26 import N, RECIPES
from snr_benchmark.tone_bound import TONE_AMPLITUDES


def known_tone_error(amplitude):
    # Ideal observer knows the tone bin and amplitude, but not the uniform phase.
    # With equal variances the normalized bin radius is Rayleigh or Rician.
    rho = amplitude*np.sqrt(N/2)/np.sqrt(.005)
    def log_lr(radius):
        z = rho*radius
        return np.log(i0e(z))+z-rho*rho/2
    threshold = brentq(log_lr, 0, 20)
    return (np.exp(-threshold**2/2)+chndtr(threshold**2,2,rho**2))/2


def main():
    # The oracle also knows the base carrier/harmonic waveform. Its noise power
    # is at least .005. Extra common Gaussian noise cannot reduce Bayes error.
    # For H1 the exact noise variance is (1+d) times H0, with d <= a^2 by
    # FFT orthogonality. Pinsker bounds the change in equal-prior error by TV/2.
    # Right endpoints give a lower sum since error decreases and TV increases.
    edges = np.linspace(*TONE_AMPLITUDES, 1025)[1:]
    d = edges**2
    tv = np.sqrt(N*(d-np.log1p(d))/4)
    error = float(np.mean([known_tone_error(a) for a in edges])-tv.mean()/2)
    ceiling = 1-4/len(RECIPES)*error
    result = dict(oracle_pair_error_lower=error,overall_population_accuracy_upper=ceiling,
                  expected_errors_lower_on_7800=7800*(1-ceiling))
    print(result)
    Path("experiments/physical_head26_20db_seed42/ceiling.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
