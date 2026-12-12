"""Compare completed (or partial) experiment histories; optional forward latency."""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch
from OurLMFRNetDepthwise100 import LMFRNet, LMFRNetDepthwise, model_stats


def read_history(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows or [r['epoch'] for r in rows] != list(range(len(rows))):
        raise ValueError(f'Empty or non-contiguous epoch history: {path}')
    return rows


def latency(model, device, iterations=100):
    model = model.to(device).eval()
    x = torch.randn(1, 3, 32, 32, device=device)
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(30):
            model(x)
        sync()
        samples = []
        for _ in range(iterations):
            sync()
            start = time.perf_counter()
            model(x)
            sync()
            samples.append((time.perf_counter() - start) * 1000)
    return {'median_ms': statistics.median(samples), 'mean_ms': statistics.mean(samples)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, default=Path('checkpoint_cifar100_original/history.csv'))
    parser.add_argument('--modified', type=Path, default=Path('checkpoint_cifar100_depthwise/history.csv'))
    parser.add_argument('--output', type=Path, default=Path('results/cifar100_depthwise'))
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    for path, conv in [(args.baseline, 'standard'), (args.modified, 'depthwise')]:
        with (path.parent / 'experiment_config.json').open(encoding='utf-8') as f:
            config = json.load(f)
        if config.get('dataset') != 'CIFAR-100' or config.get('num_classes') != 100 or config.get('conv') != conv:
            raise ValueError(f'Wrong dataset or model for {path}; need CIFAR-100 {conv}')
    runs = [('Original', read_history(args.baseline), LMFRNet(num_classes=100)),
            ('Depthwise', read_history(args.modified), LMFRNetDepthwise(num_classes=100))]
    summary = []
    for name, history, model in runs:
        best = max(history, key=lambda r: r['test_acc'])
        stats = model_stats(model)
        summary.append(dict(model=name, epochs_completed=len(history),
                            parameters=stats['parameters'], macs_conv_linear=stats['macs_conv_linear'],
                            best_test_acc=best['test_acc'], best_epoch=int(best['epoch'])+1,
                            final_test_acc=history[-1]['test_acc'],
                            total_epoch_seconds=sum(r['seconds'] for r in history)))
    with (args.output/'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    for metric, ylabel in [('acc', 'Accuracy (%)'), ('loss', 'Loss')]:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, history, _ in runs:
            ep = [r['epoch']+1 for r in history]
            for split in ('train', 'test'):
                ax.plot(ep, [r[f'{split}_{metric}'] for r in history],
                        label=f'{name} {split}', linestyle='-' if split=='test' else '--')
        if metric == 'acc':
            ax.axhline(75.82, color='gray', linestyle=':', label='Paper (75.82%)')
        ax.set(xlabel='Epoch', ylabel=ylabel, title=f'CIFAR-100: standard vs depthwise - {ylabel}')
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(args.output/f'{metric}_comparison.png', dpi=300); plt.close(fig)
    if args.benchmark:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        result = {'device': torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',
                  'torch_version': str(torch.__version__), 'precision': 'FP32', 'batch_size': 1,
                  'warmup': 30, 'iterations': 100, 'cpu_threads': 2,
                  'note': 'Synthetic input and random weights; forward only, excludes transfers and preprocessing.',
                  'models': {name: latency(model, device) for name, _, model in runs}}
        (args.output/'latency.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if any(r['epochs_completed'] != 200 for r in summary):
        print('WARNING: Not all runs contain 200 epochs; do not present as completed comparison.')


if __name__ == '__main__':
    main()
