import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms

import os
import sys
import csv
import json
import time
import random
import argparse
import numpy as np

try:
    from .experiments import (
        CONV_TYPES,
        EXPERIMENTS,
        apply_experiment_preset,
        build_model,
        format_experiments_table,
    )
    from .utils import progress_bar
    from .util.cutout import Cutout
except ImportError:
    from experiments import (
        CONV_TYPES,
        EXPERIMENTS,
        apply_experiment_preset,
        build_model,
        format_experiments_table,
    )
    from utils import progress_bar
    from util.cutout import Cutout

# To express gratitude for the following code:
# https://github.com/kuangliu/pytorch-cifar/tree/master

DATASET_CONFIG = {
    'cifar10': {
        'cls': torchvision.datasets.CIFAR10,
        'num_classes': 10,
        'mean': (0.4914, 0.4822, 0.4465),
        'std': (0.2023, 0.1994, 0.2010),
        'cutout_length': 16,
    },
    'cifar100': {
        'cls': torchvision.datasets.CIFAR100,
        'num_classes': 100,
        'mean': (0.5071, 0.4867, 0.4408),
        'std': (0.2675, 0.2565, 0.2761),
        'cutout_length': 8,
    },
}

HISTORY_FIELDS = [
    'epoch', 'train_loss', 'train_acc',
    'test_loss', 'test_top1', 'test_top5',
    'lr', 'epoch_time_sec',
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR-10 / CIFAR-100 Training')
    parser.add_argument('--experiment', default=None, choices=list(EXPERIMENTS.keys()),
                        help='named experiment preset template (explicit flags override preset)')
    parser.add_argument('--list-experiments', action='store_true',
                        help='list available --experiment presets and exit')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--resume', '-r', action='store_true',
                        help='resume from checkpoint')
    parser.add_argument('--data-dir', default='./data', type=str,
                        help='directory to store/load dataset')
    parser.add_argument('--checkpoint-dir', default=None, type=str,
                        help='directory to save/load model checkpoints and logs')
    parser.add_argument('--dataset', default=None, choices=['cifar10', 'cifar100'],
                        help='dataset to train on (default: cifar10)')
    parser.add_argument('--conv', default=None, choices=list(CONV_TYPES),
                        help='3x3 convolution type in MMConv (default: standard)')
    parser.add_argument('--act', default=None, choices=['relu', 'silu'],
                        help='activation function (default: relu)')
    parser.add_argument('--growth-rate', default=None, nargs='+', type=int,
                        help='growth rate per stage: 1 int (e.g. 16) or 4 ints (default: 24 24 24 24)')
    parser.add_argument('--block-config', default=None, nargs=4, type=int,
                        help='number of MMConv layers per stage (4 ints, default: 3 4 8 3)')
    parser.add_argument('--se', default=None, action=argparse.BooleanOptionalAction,
                        help='insert Squeeze-and-Excitation blocks after transition layers (default: False)')
    parser.add_argument('--se-reduction', default=None, type=int,
                        help='SE bottleneck reduction ratio (default: 16)')
    parser.add_argument('--label-smoothing', default=None, type=float,
                        help='label smoothing for training CrossEntropyLoss (default: 0.0)')
    parser.add_argument('--epochs', default=200, type=int,
                        help='total number of training epochs (default: 200)')
    parser.add_argument('--batch-size', default=128, type=int,
                        help='training batch size (default: 128)')
    parser.add_argument('--cutout-length', default=None, type=int,
                        help='Cutout square length (default: 16 for cifar10, 8 for cifar100; 0 disables Cutout)')
    parser.add_argument('--seed', default=42, type=int,
                        help='random seed for reproducibility (default: 42)')
    parser.add_argument('--plot', action='store_true',
                        help='generate charts from saved text outputs after training finishes')
    args = parser.parse_args()
    if args.list_experiments:
        print(format_experiments_table())
        sys.exit(0)
    return apply_experiment_preset(args)


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def build_dataloaders(args, ds_cfg):
    cutout_length = ds_cfg['cutout_length'] if args.cutout_length is None else args.cutout_length
    train_ops = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(ds_cfg['mean'], ds_cfg['std']),
    ]
    if cutout_length > 0:
        train_ops.append(Cutout(n_holes=1, length=cutout_length))

    transform_train = transforms.Compose(train_ops)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(ds_cfg['mean'], ds_cfg['std']),
    ])

    num_workers = 0 if sys.platform in ('darwin', 'win32') else 2
    dataset_cls = ds_cfg['cls']

    trainset = dataset_cls(
        root=args.data_dir, train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers)

    testset = dataset_cls(
        root=args.data_dir, train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=num_workers)

    return trainloader, testloader, list(testset.classes), cutout_length


def train_epoch(epoch, net, trainloader, criterion, optimizer, device):
    print('\nEpoch: %d' % epoch)
    net.train()
    train_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        train_loss += loss.item() * batch_size
        _, predicted = outputs.max(1)
        total += batch_size
        correct += predicted.eq(targets).sum().item()

        progress_bar(batch_idx, len(trainloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                     % (train_loss / total, 100. * correct / total, correct, total))

    return train_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(net, testloader, criterion, device, collect_preds=False, show_progress=True):
    net.eval()
    test_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    all_preds = []
    all_targets = []

    for batch_idx, (inputs, targets) in enumerate(testloader):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = net(inputs)
        loss = criterion(outputs, targets)

        batch_size = targets.size(0)
        test_loss += loss.item() * batch_size
        k = min(5, outputs.size(1))
        topk = outputs.topk(k, dim=1).indices
        predicted = topk[:, 0]
        total += batch_size
        correct_top1 += predicted.eq(targets).sum().item()
        correct_top5 += topk.eq(targets.view(-1, 1)).any(dim=1).sum().item()

        if collect_preds:
            all_preds.append(predicted.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

        if show_progress:
            progress_bar(
                batch_idx, len(testloader),
                'Loss: %.3f | Top1: %.3f%% | Top5: %.3f%% (%d/%d)'
                % (test_loss / total, 100. * correct_top1 / total,
                   100. * correct_top5 / total, correct_top1, total),
            )

    avg_loss = test_loss / total
    top1 = 100. * correct_top1 / total
    top5 = 100. * correct_top5 / total
    if collect_preds:
        return avg_loss, top1, top5, np.concatenate(all_preds), np.concatenate(all_targets)
    return avg_loss, top1, top5


def prepare_history_csv(csv_path, resume, start_epoch):
    if resume and os.path.isfile(csv_path) and start_epoch > 0:
        with open(csv_path, 'r', newline='') as f:
            rows = [r for r in csv.DictReader(f) if int(r['epoch']) < start_epoch]
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
            writer.writeheader()


def append_history_row(csv_path, row):
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writerow(row)


def save_class_analysis(output_dir, classes, targets, preds):
    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    class_csv = os.path.join(output_dir, 'class_accuracy.csv')
    with open(class_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['class_idx', 'class_name', 'correct', 'total', 'accuracy'])
        for i, name in enumerate(classes):
            total_i = int(cm[i].sum())
            correct_i = int(cm[i, i])
            acc_i = 100.0 * correct_i / total_i if total_i > 0 else 0.0
            writer.writerow([i, name, correct_i, total_i, f'{acc_i:.4f}'])

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_idx = np.argsort(cm_off.ravel())[::-1][:10]
    conf_csv = os.path.join(output_dir, 'top_confusions.csv')
    with open(conf_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['true_class', 'pred_class', 'count'])
        for idx in flat_idx:
            t_i, p_i = divmod(int(idx), num_classes)
            count = int(cm_off[t_i, p_i])
            if count > 0:
                writer.writerow([classes[t_i], classes[p_i], count])


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    ds_cfg = DATASET_CONFIG[args.dataset]

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Data
    print(f'==> Preparing data ({args.dataset})..')
    trainloader, testloader, classes, cutout_length = build_dataloaders(args, ds_cfg)

    # Model
    print(
        f'==> Building model (dataset={args.dataset}, conv={args.conv}, '
        f'act={args.act}, growth_rate={args.growth_rate}, block_config={args.block_config}, '
        f'se={args.se}, label_smoothing={args.label_smoothing})..'
    )
    net = build_model(
        num_classes=ds_cfg['num_classes'],
        act=args.act,
        conv=args.conv,
        se=args.se,
        se_reduction=args.se_reduction,
        growth_rate=args.growth_rate,
        block_config=args.block_config,
    )
    n_params = sum(p.numel() for p in net.parameters())
    net = net.to(device)
    if device == 'cuda':
        net = torch.nn.DataParallel(net)
        cudnn.benchmark = True

    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()  # Unsmoothed for fair test_loss comparison
    optimizer = optim.SGD(net.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_top5 = 0.0
    best_epoch = -1
    start_epoch = 0
    elapsed_prev = 0.0

    best_ckpt_path = os.path.join(args.checkpoint_dir, 'ckpt.pth')
    last_ckpt_path = os.path.join(args.checkpoint_dir, 'last_ckpt.pth')
    history_csv_path = os.path.join(args.checkpoint_dir, 'history.csv')

    if args.resume:
        print('==> Resuming from checkpoint..')
        assert os.path.isdir(args.checkpoint_dir), 'Error: no checkpoint directory found!'
        resume_path = last_ckpt_path if os.path.isfile(last_ckpt_path) else best_ckpt_path
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)

        ckpt_act = checkpoint.get('act', 'relu')
        if ckpt_act != args.act:
            raise ValueError(
                f"Checkpoint activation '{ckpt_act}' does not match --act '{args.act}'."
            )
        ckpt_dataset = checkpoint.get('dataset', 'cifar10')
        if ckpt_dataset != args.dataset:
            raise ValueError(
                f"Checkpoint dataset '{ckpt_dataset}' does not match --dataset '{args.dataset}'."
            )
        ckpt_conv = checkpoint.get('conv', 'standard')
        if ckpt_conv != args.conv:
            raise ValueError(
                f"Checkpoint conv '{ckpt_conv}' does not match --conv '{args.conv}'."
            )
        ckpt_se = checkpoint.get('se', False)
        if ckpt_se != args.se:
            raise ValueError(
                f"Checkpoint se '{ckpt_se}' does not match --se '{args.se}'."
            )
        ckpt_gr = checkpoint.get('growth_rate', [24, 24, 24, 24])
        if list(ckpt_gr) != args.growth_rate:
            raise ValueError(
                f"Checkpoint growth_rate '{ckpt_gr}' does not match --growth-rate '{args.growth_rate}'."
            )
        ckpt_bc = checkpoint.get('block_config', [3, 4, 8, 3])
        if list(ckpt_bc) != args.block_config:
            raise ValueError(
                f"Checkpoint block_config '{ckpt_bc}' does not match --block-config '{args.block_config}'."
            )

        net.load_state_dict(checkpoint['net'])
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        best_acc = checkpoint.get('best_acc', checkpoint['acc'])
        best_top5 = checkpoint.get('best_top5', checkpoint.get('top5', 0.0))
        best_epoch = checkpoint.get('best_epoch', checkpoint['epoch'])
        elapsed_prev = checkpoint.get('elapsed_sec', 0.0)
        start_epoch = checkpoint['epoch'] + 1
        print(f'Resumed from {resume_path} (epoch {checkpoint["epoch"]}, best_acc={best_acc:.3f}%)')

    prepare_history_csv(history_csv_path, args.resume, start_epoch)

    final_test_loss = 0.0
    final_test_top1 = 0.0
    final_test_top5 = 0.0
    t0_all = time.time()

    for epoch in range(start_epoch, args.epochs):
        t0_ep = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_epoch(epoch, net, trainloader, train_criterion, optimizer, device)
        test_loss, test_top1, test_top5 = evaluate(net, testloader, eval_criterion, device)
        scheduler.step()

        ep_time = time.time() - t0_ep
        final_test_loss = test_loss
        final_test_top1 = test_top1
        final_test_top5 = test_top5

        if test_top1 > best_acc:
            print('Saving..')
            best_acc = test_top1
            best_top5 = test_top5
            best_epoch = epoch
            best_state = {
                'net': net.state_dict(),
                'acc': best_acc,
                'top5': best_top5,
                'epoch': epoch,
                'conv': args.conv,
                'act': args.act,
                'growth_rate': args.growth_rate,
                'block_config': args.block_config,
                'se': args.se,
                'se_reduction': args.se_reduction,
                'dataset': args.dataset,
                'label_smoothing': args.label_smoothing,
            }
            torch.save(best_state, best_ckpt_path)

        last_state = {
            'net': net.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'acc': test_top1,
            'top5': test_top5,
            'best_acc': best_acc,
            'best_top5': best_top5,
            'best_epoch': best_epoch,
            'epoch': epoch,
            'conv': args.conv,
            'act': args.act,
            'growth_rate': args.growth_rate,
            'block_config': args.block_config,
            'se': args.se,
            'se_reduction': args.se_reduction,
            'dataset': args.dataset,
            'label_smoothing': args.label_smoothing,
            'elapsed_sec': elapsed_prev + (time.time() - t0_all),
        }
        torch.save(last_state, last_ckpt_path)

        append_history_row(history_csv_path, {
            'epoch': epoch,
            'train_loss': f'{train_loss:.6f}',
            'train_acc': f'{train_acc:.4f}',
            'test_loss': f'{test_loss:.6f}',
            'test_top1': f'{test_top1:.4f}',
            'test_top5': f'{test_top5:.4f}',
            'lr': f'{current_lr:.8f}',
            'epoch_time_sec': f'{ep_time:.3f}',
        })

    total_time = elapsed_prev + (time.time() - t0_all)

    # Final evaluation on best checkpoint to export text-based per-class metrics & summary
    best_test_loss = final_test_loss
    if os.path.isfile(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(best_ckpt['net'])
        best_test_loss, best_acc, best_top5, preds, targets = evaluate(
            net, testloader, eval_criterion, device, collect_preds=True, show_progress=False
        )
        save_class_analysis(args.checkpoint_dir, classes, targets, preds)

    summary = {
        'experiment': args.experiment,
        'dataset': args.dataset,
        'num_classes': ds_cfg['num_classes'],
        'conv': args.conv,
        'act': args.act,
        'growth_rate': args.growth_rate,
        'block_config': args.block_config,
        'se': args.se,
        'se_reduction': args.se_reduction if args.se else None,
        'label_smoothing': args.label_smoothing,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'cutout_length': cutout_length,
        'seed': args.seed,
        'params': n_params,
        'best_epoch': best_epoch,
        'best_top1': round(best_acc, 4),
        'best_top5': round(best_top5, 4),
        'best_test_loss': round(best_test_loss, 6),
        'final_test_top1': round(final_test_top1, 4),
        'final_test_top5': round(final_test_top5, 4),
        'final_test_loss': round(final_test_loss, 6),
        'total_time_sec': round(total_time, 2),
    }
    summary_path = os.path.join(args.checkpoint_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(
        f'\n==> Done! Best Top-1: {best_acc:.3f}% | Top-5: {best_top5:.3f}% '
        f'(Epoch {best_epoch}) | Summary saved to {summary_path}'
    )

    if args.plot:
        try:
            from .plot_results import generate_plots
        except ImportError:
            from plot_results import generate_plots
        generate_plots(args.checkpoint_dir)


if __name__ == '__main__':
    main()
