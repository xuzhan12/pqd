"""Accuracy of one condition across seeds: per-seed values, mean and spread.

The main benchmark runs every condition with seed 42.  This script adds runs
made with other seeds (``snr_benchmark.run --seed 43 --output <root>``) and
reports, per model, the test accuracy of every seed and their mean and standard
deviation.  The last two lines apply the benchmark's rule seed by seed: of the
candidate configurations, the one with the best validation accuracy, and
whether that run meets the condition's target.

    python -m snr_benchmark.seeds --condition 20dB experiments/ieee1159_26_snr \\
        experiments/ieee1159_26_snr_seeds/s43 experiments/ieee1159_26_snr_seeds/s44
"""
import argparse
import json
from pathlib import Path

import numpy as np

from snr_benchmark import CHALLENGERS, CONTROLS, MODEL_LABELS, TARGETS


def load(root, condition):
    """model -> (validation, test) accuracies in percent of ``condition`` under ``root``."""
    runs = {}
    for path in sorted(Path(root).glob(f'{condition}/*/metrics.json')):
        metrics = json.loads(path.read_text(encoding='utf-8'))
        if metrics['model'] in MODEL_LABELS:
            runs[metrics['model']] = (100 * metrics['best_val_accuracy'], 100 * metrics['test_accuracy'])
    return runs


def met(own, rivals, target):
    """The benchmark's target: at least ``target`` and above every control."""
    return own >= 100 * target and all(own > rival for rival in rivals)


def across_seeds(roots, condition):
    """Test accuracy per model and seed; and per seed the candidate chosen on validation.

    The second part lists ``(model, test accuracy, control accuracies)`` for the
    candidate with the best validation accuracy of that seed, when there is one.
    """
    per_seed = [load(root, condition) for root in roots]
    series = {}
    for model in dict.fromkeys((*CHALLENGERS, *CONTROLS)):
        values = [runs[model][1] for runs in per_seed if model in runs]
        if values:
            series[model] = values
    selected = []
    for runs in per_seed:
        candidates = [m for m in CHALLENGERS if m in runs]
        if candidates:
            best = max(candidates, key=lambda m: runs[m][0])
            selected.append((best, runs[best][1], [runs[m][1] for m in CONTROLS if m in runs]))
    return series, selected


def report(roots, condition):
    series, selected = across_seeds(roots, condition)
    if not series:
        raise SystemExit(f'No metrics.json of {condition} under the given roots')
    target = TARGETS[condition]
    print(f'{condition}, {len(roots)} root(s): target {100 * target:g}% and above both controls')
    for model, values in series.items():
        spread = np.std(values, ddof=1) if len(values) > 1 else 0.0
        print(f'  {MODEL_LABELS[model]:72s}' + ' '.join(f'{v:7.2f}' for v in values)
              + f'   mean {np.mean(values):.2f} +- {spread:.2f}')
    print('  chosen on validation: ' + '; '.join(f'{MODEL_LABELS[m]} {own:.2f}' for m, own, _ in selected))
    passed = sum(met(own, rivals, target) for _, own, rivals in selected)
    print(f'  meets the target in {passed} of {len(selected)} root(s)')
    return series, selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--condition', default='20dB', choices=tuple(TARGETS))
    parser.add_argument('roots', nargs='+', help='one experiment root per seed')
    args = parser.parse_args()
    report(args.roots, args.condition)
