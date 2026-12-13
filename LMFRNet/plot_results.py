import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


PAPER_TOP1 = {
    'cifar100': 75.82,
}


def load_summary(exp_dir: Path) -> dict:
    summary_path = exp_dir / 'summary.json'
    if summary_path.is_file():
        with open(summary_path, 'r') as f:
            return json.load(f)
    return {}


def plot_training_curves(exp_dir: Path, out_dir: Path, summary: dict):
    csv_path = exp_dir / 'history.csv'
    if not csv_path.is_file():
        print(f'[SKIP] history.csv not found in {exp_dir}')
        return None

    epochs, train_loss, train_acc, test_loss, test_top1, test_top5 = [], [], [], [], [], []
    with open(csv_path, 'r', newline='') as f:
        for row in csv.DictReader(f):
            epochs.append(int(row['epoch']))
            train_loss.append(float(row['train_loss']))
            train_acc.append(float(row['train_acc']))
            test_loss.append(float(row['test_loss']))
            test_top1.append(float(row['test_top1']))
            test_top5.append(float(row['test_top5']))

    if not epochs:
        print(f'[SKIP] history.csv is empty in {exp_dir}')
        return None

    title_tag = exp_dir.name
    dataset = summary.get('dataset', '')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_acc, label='Train Top-1', alpha=0.8)
    axes[0].plot(epochs, test_top1, label='Test Top-1', alpha=0.95)
    axes[0].plot(epochs, test_top5, label='Test Top-5', alpha=0.75, linestyle=':')
    if dataset in PAPER_TOP1:
        paper_acc = PAPER_TOP1[dataset]
        axes[0].axhline(paper_acc, color='red', linestyle='--',
                        label=f'Paper Top-1 ({paper_acc:.2f}%)')
        axes[0].axhline(paper_acc * 0.95, color='green', linestyle='-.',
                        label=f'95% Threshold ({paper_acc * 0.95:.2f}%)')
    axes[0].set_title(f'Accuracy vs Epoch ({title_tag})')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(epochs, train_loss, label='Train Loss', alpha=0.85)
    axes[1].plot(epochs, test_loss, label='Test Loss (unsmoothed)', alpha=0.9)
    axes[1].set_title(f'Loss vs Epoch ({title_tag})')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Cross-Entropy Loss')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_png = out_dir / 'training_curves.png'
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f'Saved: {out_png}')
    return out_png


def plot_class_accuracy(exp_dir: Path, out_dir: Path):
    class_csv = exp_dir / 'class_accuracy.csv'
    if not class_csv.is_file():
        print(f'[SKIP] class_accuracy.csv not found in {exp_dir}')
        return None

    rows = []
    with open(class_csv, 'r', newline='') as f:
        for row in csv.DictReader(f):
            rows.append((row['class_name'], float(row['accuracy'])))

    if not rows:
        return None

    rows_sorted = sorted(rows, key=lambda x: x[1])
    title_tag = exp_dir.name

    if len(rows_sorted) <= 15:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh([x[0] for x in rows_sorted], [x[1] for x in rows_sorted], color='#4C72B0')
        ax.set_title(f'Per-Class Accuracy - {title_tag}')
        ax.set_xlabel('Accuracy (%)')
        ax.set_xlim(0, 100)
        ax.grid(axis='x', alpha=0.3)
    else:
        worst10 = rows_sorted[:10]
        best10 = rows_sorted[-10:][::-1]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        axes[0].barh([x[0] for x in worst10][::-1], [x[1] for x in worst10][::-1], color='#C44E52')
        axes[0].set_title(f'10 Lowest Classes - {title_tag}')
        axes[0].set_xlabel('Accuracy (%)')
        axes[0].set_xlim(0, 100)
        axes[0].grid(axis='x', alpha=0.3)

        axes[1].barh([x[0] for x in best10][::-1], [x[1] for x in best10][::-1], color='#55A868')
        axes[1].set_title(f'10 Highest Classes - {title_tag}')
        axes[1].set_xlabel('Accuracy (%)')
        axes[1].set_xlim(0, 100)
        axes[1].grid(axis='x', alpha=0.3)

    plt.tight_layout()
    out_png = out_dir / 'class_accuracy_analysis.png'
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f'Saved: {out_png}')
    return out_png


def generate_plots(exp_dir, out_dir=None):
    exp_path = Path(exp_dir)
    out_path = Path(out_dir) if out_dir else exp_path
    out_path.mkdir(parents=True, exist_ok=True)
    summary = load_summary(exp_path)
    plot_training_curves(exp_path, out_path, summary)
    plot_class_accuracy(exp_path, out_path)
    return summary


def print_summary_table(exp_dirs):
    entries = []
    for d in exp_dirs:
        p = Path(d)
        s = load_summary(p)
        if s:
            entries.append((p.name, s))

    if not entries:
        return

    print('\n' + '=' * 127)
    print(f"{'Experiment':28s} | {'Dataset':8s} | {'Conv':9s} | {'Act':4s} | {'GR':4s} | {'SE':3s} | {'LS':4s} | {'Params':>9s} | {'Top-1':>7s} | {'Top-5':>7s} | {'Best Ep':>7s}")
    print('-' * 127)
    for name, s in entries:
        se_flag = 'yes' if s.get('se', False) else 'no'
        gr = s.get('growth_rate', [24, 24, 24, 24])
        gr_str = str(gr[0]) if isinstance(gr, list) and len(set(gr)) == 1 else (','.join(str(x) for x in gr) if isinstance(gr, list) else str(gr))
        print(
            f"{name:28s} | {s.get('dataset', '-'):8s} | {str(s.get('conv', 'standard')):9s} | "
            f"{str(s.get('act', '-')).upper():4s} | {gr_str:>4s} | {se_flag:3s} | "
            f"{float(s.get('label_smoothing', 0.0)):4.2f} | {int(s.get('params', 0)):>9,d} | "
            f"{float(s.get('best_top1', 0.0)):6.2f}% | {float(s.get('best_top5', 0.0)):6.2f}% | "
            f"{int(s.get('best_epoch', -1)):>7d}"
        )
    print('=' * 127)


def main():
    parser = argparse.ArgumentParser(
        description='Generate matplotlib charts and summary tables from saved text outputs.'
    )
    parser.add_argument('exp_dirs', nargs='+',
                        help='one or more experiment directories containing history.csv / summary.json')
    parser.add_argument('--out-dir', default=None,
                        help='optional output directory for charts (only used with a single exp_dir)')
    args = parser.parse_args()

    if args.out_dir and len(args.exp_dirs) > 1:
        raise ValueError('--out-dir can only be used when plotting a single experiment directory.')

    for d in args.exp_dirs:
        generate_plots(d, out_dir=args.out_dir)

    print_summary_table(args.exp_dirs)


if __name__ == '__main__':
    main()
