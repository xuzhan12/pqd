"""Collect run metrics into one accuracy table and check the target of each condition.

Every condition trains its own models, so DualBranchRepVGG takes, per condition,
the candidate configuration with the best validation accuracy; the test split is
not consulted for that choice.  The target holds for a condition when that run
reaches the condition's accuracy target on the test split and is above both
controls there.

    python -m snr_benchmark.summarize
    python -m snr_benchmark.summarize --output experiments/ieee1159_26_snr
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from snr_benchmark import CHALLENGER, CHALLENGERS, CONTROLS, MODEL_LABELS, TARGETS, data

RAIL = 0.3  # how far a target line extends beyond its conditions, in x steps


def collect(root):
    table = {}
    for path in sorted(Path(root).glob('*/*/metrics.json')):
        metrics = json.loads(path.read_text(encoding='utf-8'))
        table[(metrics['condition'], metrics['model'])] = metrics
    return table


def top_confusions(metrics, k=5):
    """The k most frequent (true class -> predicted class) mistakes on the test split."""
    confusion = np.asarray(metrics['test_confusion'])
    names = metrics['class_names']
    pairs = sorted(((int(confusion[i, j]), i, j) for i in range(len(names))
                    for j in range(len(names)) if i != j), reverse=True)[:k]
    return [(names[i], names[j], n) for n, i, j in pairs]


def select(table, condition):
    """The challenger candidate of ``condition`` with the best validation accuracy."""
    runs = [(table[(condition, m)]['best_val_accuracy'], m) for m in CHALLENGERS if (condition, m) in table]
    return max(runs)[1] if runs else None


def targets_for(conditions, target):
    """Accuracy target per condition: ``target`` everywhere, else the per-condition default."""
    if target is not None:
        return {c: float(target) for c in conditions}
    return {c: TARGETS[c] for c in conditions}


def percent(value):
    return '--' if value is None else f'{value:.2f}'


def plot_accuracy(root, conditions, table, chosen, targets):
    """One line each for DualBranchRepVGG (the run chosen per condition) and the controls."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    points = {'dual': [(i, 100 * table[(c, chosen[c])]['test_accuracy'])
                       for i, c in enumerate(conditions) if chosen[c]]}
    for model in CONTROLS:
        points[model] = [(i, 100 * table[(c, model)]['test_accuracy'])
                         for i, c in enumerate(conditions) if (c, model) in table]
    labels = {'dual': 'DualBranchRepVGG (configuration chosen on validation)'}
    for key, pts in points.items():
        if pts:
            axis.plot(*zip(*pts), marker='o', label=labels.get(key, MODEL_LABELS[key]))
    # One dashed target line per distinct target, across the conditions that share it.
    for value in sorted(set(targets.values())):
        xs = [i for i, c in enumerate(conditions) if targets[c] == value]
        axis.plot([min(xs) - RAIL, max(xs) + RAIL], [100 * value] * 2, color='gray', linestyle='--',
                  linewidth=1, label=f'{100 * value:g}% target')
    values = [y for p in points.values() for _, y in p]
    low, high = min(values), max(values)
    axis.set_ylim(low - 0.08 * (high - low), high + 0.14 * (high - low))
    # At every noise level the labels are stacked upwards in order of accuracy, so
    # that they stay readable when the models are within a few tenths of a point.
    gap = 0.055 * (high - low)
    for x in range(len(conditions)):
        level = -float('inf')
        for y, _ in sorted((y, key) for key, p in points.items() for i, y in p if i == x):
            level = max(y, level + gap)
            axis.annotate(f'{y:.2f}', (x, level), textcoords='offset points', xytext=(0, 4),
                          ha='center', fontsize=8, bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none'))
    axis.set_xticks(range(len(conditions)))
    axis.set_xticklabels(['no noise' if c == 'clean' else c for c in conditions])
    axis.set_xlabel('Additive Gaussian noise level (matched train/test SNR)')
    axis.set_ylabel('Test accuracy (%)')
    axis.set_title('IEEE 1159 26-class dataset, seed 42')
    axis.grid(alpha=0.3)
    axis.legend(loc='lower left', fontsize=8)
    figure.tight_layout()
    figure.savefig(Path(root) / 'accuracy_vs_snr.png', dpi=160)
    plt.close(figure)


def write_markdown(root, conditions, models, table, checks, targets):
    """REPORT.md: the main table, the single-configuration table, ablations, every run."""

    def accuracy(condition, model):
        return 100 * table[(condition, model)]['test_accuracy'] if (condition, model) in table else None

    def control_best(condition):
        rivals = [accuracy(condition, m) for m in CONTROLS]
        return max(rivals) if all(v is not None for v in rivals) else None

    headline = set(CHALLENGERS) | set(CONTROLS)
    main = [m for m in models if m in headline]
    ablations = [m for m in models if m not in headline]
    lines = (['# IEEE 1159 26 类数据集 SNR 对比（seed 42）', '',
              '每个条件（无噪声、40、30、20 dB）各自训练并在同条件测试集上评估；所有模型共用同一训练配方，',
              '同一条件下看到的带噪数据完全相同（按种子生成）。表中为测试集准确率（%）。', '',
              'DualBranchRepVGG 有两个候选配置（' + '；'.join(MODEL_LABELS[m] for m in CHALLENGERS) + '），',
              '每个条件取验证集准确率最高的那个；这个选择不看测试集。', '',
              '## 主表：DualBranchRepVGG（每个条件按验证集选配置）与两个对照', '',
              '| 条件 | DualBranchRepVGG 所选配置 | 验证 | 测试 | RepVGG-A0 | 2D-DSCNN | 目标 | 达标 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |'])
    for check in checks:
        met = '是' if check['met'] else '否'
        lines.append(f"| {check['condition']} | {check['dual_branch_model'] or '--'} | "
                     f"{percent(check['dual_branch_val'])} | {percent(check['dual_branch_accuracy'])} | "
                     f"{percent(check['repvgg_accuracy'])} | {percent(check['dscnn_accuracy'])} | "
                     f"{check['target']} | {met} |")
    lines += ['', f'## 单一配置：{MODEL_LABELS[CHALLENGER]}', '',
              '每个条件都用同一配置时的结果，便于与主表对照。', '',
              '| 条件 | 测试 | 对照最高 | 目标 | 达标 |', '| --- | ---: | ---: | ---: | --- |']
    for condition in conditions:
        own, best = accuracy(condition, CHALLENGER), control_best(condition)
        met = own is not None and best is not None and own >= 100 * targets[condition] and own > best
        lines.append(f"| {condition} | {percent(own)} | {percent(best)} | {100 * targets[condition]:g}% | "
                     f"{'是' if met else '否'} |")
    if ablations:
        lines += ['', '## 消融：其他配置与读同一前端的对照', '',
                  '| 条件 | ' + ' | '.join(MODEL_LABELS[m] for m in ablations) + ' |',
                  '| --- | ' + ' | '.join('---:' for _ in ablations) + ' |']
        for condition in conditions:
            cells = ' | '.join(percent(accuracy(condition, m)) for m in ablations)
            lines.append(f'| {condition} | {cells} |')
    lines += ['', '## 各运行的验证集最佳轮次与参数量', '',
              '| 条件 | 模型 | 参数量 | 最佳轮次 / 运行轮数 | 验证准确率 (%) | 测试准确率 (%) | 宏 F1 (%) |',
              '| --- | --- | ---: | --- | ---: | ---: | ---: |']
    for (condition, model), metrics in sorted(table.items()):
        lines.append(f"| {condition} | {MODEL_LABELS[model]} | {metrics['n_parameters'] / 1e6:.2f} M | "
                     f"{metrics['best_epoch']} / {metrics['epochs_run']} | {100 * metrics['best_val_accuracy']:.2f} | "
                     f"{100 * metrics['test_accuracy']:.2f} | {100 * metrics['test_macro_f1']:.2f} |")
    (Path(root) / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def summarize(root, target=None):
    root = Path(root)
    table = collect(root)
    if not table:
        raise SystemExit(f'No metrics.json under {root}')
    conditions = [c for c in data.CONDITIONS if any((c, m) in table for m in MODEL_LABELS)]
    models = [m for m in MODEL_LABELS if any((c, m) in table for c in conditions)]
    targets = targets_for(conditions, target)
    chosen = {c: select(table, c) for c in conditions}

    def accuracy(condition, model):
        return 100 * table[(condition, model)]['test_accuracy'] if (condition, model) in table else None

    wide = [dict(condition=c, snr_db=data.snr_db(c),
                 **{MODEL_LABELS[m]: accuracy(c, m) for m in models}) for c in conditions]
    with (root / 'accuracy_table.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(wide[0]))
        writer.writeheader()
        writer.writerows(wide)
    long = []
    for (condition, model), metrics in sorted(table.items()):
        long.append(dict(condition=condition, model=MODEL_LABELS[model], snr_db=metrics['snr_db'],
                         best_epoch=metrics['best_epoch'], epochs_run=metrics['epochs_run'],
                         best_val_accuracy=f"{100 * metrics['best_val_accuracy']:.3f}",
                         test_accuracy=f"{100 * metrics['test_accuracy']:.3f}",
                         test_macro_f1=f"{100 * metrics['test_macro_f1']:.3f}",
                         n_parameters=metrics['n_parameters']))
    with (root / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(long[0]))
        writer.writeheader()
        writer.writerows(long)

    print('Test accuracy (%) on the test split of the same condition')
    print('condition'.ljust(12) + ''.join(MODEL_LABELS[m].rjust(36) for m in models))
    for row in wide:
        print(row['condition'].ljust(12) + ''.join(
            (f'{row[MODEL_LABELS[m]]:.2f}' if row[MODEL_LABELS[m]] is not None else '--').rjust(36) for m in models))

    checks, all_met = [], True
    for condition in conditions:
        model = chosen[condition]
        own = accuracy(condition, model) if model else None
        val = 100 * table[(condition, model)]['best_val_accuracy'] if model else None
        rivals = {m: accuracy(condition, m) for m in CONTROLS}
        complete = own is not None and all(v is not None for v in rivals.values())
        best_rival = max(rivals.values()) if complete else None
        met = complete and own >= 100 * targets[condition] and own > best_rival
        all_met &= met
        checks.append(dict(condition=condition, dual_branch_model=MODEL_LABELS[model] if model else '',
                           dual_branch_val=val, dual_branch_accuracy=own,
                           **{f'{m}_accuracy': v for m, v in rivals.items()},
                           best_control_accuracy=best_rival,
                           margin_pp=None if best_rival is None else own - best_rival,
                           target=f"{100 * targets[condition]:g}%", met=met))
        shown_rival = f'{best_rival:.2f}%' if best_rival is not None else 'incomplete'
        name = MODEL_LABELS[model] if model else 'no challenger'
        print(f"{condition}: {name} "
              f"{own if own is None else f'{own:.2f}%'} vs best control {shown_rival} -> {'PASS' if met else 'NOT MET'}")
    with (root / 'target_check.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    print(f'Overall: {"all conditions meet the target" if all_met else "target not met in every condition"}')
    for condition in conditions:
        for model in models:
            if (condition, model) in table:
                pairs = ', '.join(f'{a} -> {b} ({n})' for a, b, n in top_confusions(table[(condition, model)]))
                print(f'{condition} {MODEL_LABELS[model]} confusions: {pairs}')
    if all(chosen[c] for c in conditions) and all(
            accuracy(c, m) is not None for c in conditions for m in CONTROLS):
        plot_accuracy(root, conditions, table, chosen, targets)
    write_markdown(root, conditions, models, table, checks, targets)
    return all_met


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default='experiments/ieee1159_26_snr')
    parser.add_argument('--target', type=float, default=None,
                        help='accuracy target for every condition (default: the per-condition targets)')
    args = parser.parse_args()
    summarize(args.output, args.target)
