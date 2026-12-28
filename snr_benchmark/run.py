"""Train and test the three models under each noise condition.

Every model of a condition sees exactly the same seeded noisy waveforms and
is trained with the same recipe; only the architecture differs.

    python -m snr_benchmark.run                       # 4 conditions x 3 models
    python -m snr_benchmark.run --conditions 20dB --models dual
    python -m snr_benchmark.run --limit 1024 --epochs 1   # smoke test
"""
import argparse
import json
import time
from pathlib import Path

import torch

from snr_benchmark import data
from snr_benchmark.models import MODEL_LABELS, build_model
from snr_benchmark.train_eval import Recipe, train_and_evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default=str(data.DEFAULT_DATA_DIR))
    parser.add_argument('--output', default='experiments/ieee1159_26_snr')
    parser.add_argument('--conditions', nargs='+', default=list(data.CONDITIONS), choices=data.CONDITIONS)
    parser.add_argument('--models', nargs='+', default=list(MODEL_LABELS), choices=list(MODEL_LABELS))
    parser.add_argument('--epochs', type=int, default=100,
                        help='maximum epochs; early stopping (15 without validation gain) still applies')
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--precision', default='fp32', choices=['fp32', 'bf16', 'fp16'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tag', default='', help='suffix for the run directory, e.g. a variant name')
    parser.add_argument('--limit', type=int, default=0, help='smoke test: samples per split (0 = all)')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--gpu-memory-fraction', type=float, default=0.0,
                        help='cap this process at a share of GPU memory (0 = no cap); useful when sharing a GPU')
    args = parser.parse_args()
    if args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    recipe = Recipe(epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                    precision=args.precision, seed=args.seed)
    metadata = json.loads((Path(args.data_dir) / 'dataset_stats.json').read_text(encoding='utf-8'))
    root = Path(args.output)
    log_path = root / f'run_{time.strftime("%Y%m%d_%H%M%S")}.log'
    root.mkdir(parents=True, exist_ok=True)

    def log(message):
        print(message, flush=True)
        with log_path.open('a', encoding='utf-8') as handle:
            handle.write(message + '\n')

    log(f'arguments: {vars(args)}')
    for condition in args.conditions:
        splits = {split: data.noisy_split(args.data_dir, split, condition, args.seed) for split in data.SPLITS}
        if args.limit:
            splits = {split: (x[:args.limit], y[:args.limit]) for split, (x, y) in splits.items()}
        hashes = {split: data.sha256(x) for split, (x, _) in splits.items()}
        for name in args.models:
            out = root / condition / (name + args.tag)
            if (out / 'metrics.json').exists() and not args.overwrite:
                log(f'skip {out}: metrics.json exists')
                continue
            model = build_model(name, len(metadata['class_names']),
                                n_samples=metadata['signal_length'], fs=metadata['fs'])
            info = dict(model=name, label=MODEL_LABELS[name], condition=condition, snr_db=data.snr_db(condition),
                        dataset=args.data_dir, data_sha256=hashes, class_names=metadata['class_names'])
            started = time.perf_counter()
            metrics = train_and_evaluate(model, splits, recipe, out, info, log=log)
            log(f"done {out}: test_acc={metrics['test_accuracy']:.5f} "
                f"val_acc={metrics['best_val_accuracy']:.5f} best_epoch={metrics['best_epoch']} "
                f"({time.perf_counter() - started:.0f}s)")


if __name__ == '__main__':
    main()
