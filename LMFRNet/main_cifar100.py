import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn


import os
import argparse
import time
import random
import numpy as np
import csv
import json

try:
    from .OurLMFRNetDepthwise100 import LMFRNet, LMFRNetDepthwise, model_stats
except ImportError:
    from OurLMFRNetDepthwise100 import LMFRNet, LMFRNetDepthwise, model_stats

# To express gratitude for the following code:
# https://github.com/kuangliu/pytorch-cifar/tree/master


def main():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR100 Training')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--resume', '-r', action='store_true',
                        help='legacy flag; full checkpoint resume is automatic')
    parser.add_argument('--data-dir', default='./data', type=str,
                        help='directory to store/load CIFAR-100 dataset')
    parser.add_argument('--checkpoint-dir', default=None, type=str,
                        help='directory to save/load model checkpoints')
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--fresh', action='store_true', help='start in an empty checkpoint directory only')
    parser.add_argument('--stop-after', type=int, default=None, help='stop after this many epochs in total; keeps full schedule')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--conv', choices=['depthwise', 'standard'], default='depthwise')
    parser.add_argument('--profile-only', action='store_true', help='print architecture metrics without training or GPU')
    parser.add_argument('--seed', type=int, default=42, help='initial RNG seed (does not guarantee deterministic CUDA kernels)')
    args = parser.parse_args()
    block_config = [3, 4, 8, 3]
    growth_rate = [24] * 4
    if args.profile_only:
        torch.set_num_threads(2)
        for name, model in [('standard', LMFRNet(num_classes=100)), ('depthwise', LMFRNetDepthwise(num_classes=100))]:
            print(name, model_stats(model))
        return
    import torchvision
    import torchvision.transforms as transforms
    try:
        from .utils import progress_bar
        from .util.cutout import Cutout
    except ImportError:
        from utils import progress_bar
        from util.cutout import Cutout
    if args.checkpoint_dir is None:
        args.checkpoint_dir = './checkpoint_cifar100_depthwise' if args.conv == 'depthwise' else './checkpoint_cifar100_original' 
    if args.stop_after is not None and args.stop_after < 1:
        parser.error('--stop-after must be positive')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        parser.error('CUDA unavailable. Install CUDA-enabled PyTorch before training.')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    if args.epochs < 1:
        parser.error('--epochs must be positive')

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    last_path = os.path.join(args.checkpoint_dir, 'last.pth')
    best_path = os.path.join(args.checkpoint_dir, 'best.pth')
    legacy_path = os.path.join(args.checkpoint_dir, 'ckpt.pth')
    previous_path = os.path.join(args.checkpoint_dir, 'previous.pth')
    if args.fresh and os.listdir(args.checkpoint_dir):
        parser.error('--fresh requires a new checkpoint directory; existing files are protected')
    if not os.path.exists(last_path) and any(os.path.exists(p) for p in (best_path, legacy_path, previous_path, os.path.join(args.checkpoint_dir, 'history.csv'))):
        parser.error('No last.pth but older checkpoints exist. Use a new directory or recover a full checkpoint explicitly.')
    existing_config = os.path.join(args.checkpoint_dir, 'experiment_config.json')
    if os.path.exists(existing_config):
        with open(existing_config, encoding='utf-8') as f:
            saved = json.load(f)
        if saved.get('dataset') != 'CIFAR-100' or saved.get('num_classes') != 100 or saved.get('conv') != args.conv:
            parser.error('Checkpoint directory is for a different dataset or convolution. Use a new directory.')
    if args.resume and not os.path.exists(last_path):
        parser.error('No full checkpoint to resume.')

    def atomic_save(state, path):
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    best_acc = 0  # best test accuracy
    start_epoch = 0  # start from epoch 0 or last checkpoint epoch

    # Data
    print('==> Preparing data..')
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        Cutout(n_holes=1, length=16),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    path = args.data_dir

    trainset = torchvision.datasets.CIFAR100(
        root=path, train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=args.workers)

    testset = torchvision.datasets.CIFAR100(
        root=path, train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=args.workers)

    assert len(trainset.classes) == len(testset.classes) == 100

    # Model
    print('==> Building model..')
    net = LMFRNetDepthwise(num_classes=100) if args.conv == 'depthwise' else LMFRNet(num_classes=100)
    # Profile on CPU, prior to moving to CUDA; no training data consumed.
    stats = model_stats(net)
    param_count = stats['parameters']
    print(f"Convolution: {args.conv}; Conv/Linear MACs: {stats['macs_conv_linear']:,}", flush=True)
    print(f'MF blocks: {block_config}; Growth rate: {growth_rate}; Parameters: {param_count:,}', flush=True)
    net = net.to(device)
    if device == 'cuda':
        net = torch.nn.DataParallel(net)
        cudnn.benchmark = True

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


    history = []
    if os.path.exists(last_path):
        # Only load checkpoints created by this trusted script.
        checkpoint = torch.load(last_path, map_location='cpu', weights_only=False)
        if checkpoint.get('dataset') != 'CIFAR-100' or checkpoint.get('num_classes') != 100 or checkpoint.get('conv') != args.conv or checkpoint.get('block_config') != block_config or checkpoint.get('growth_rate') != growth_rate or checkpoint.get('seed') != args.seed:
            raise ValueError('Checkpoint is from a different experiment. Use a new checkpoint directory or the original --conv and --seed.')
        if checkpoint['epochs'] != args.epochs or checkpoint['initial_lr'] != args.lr:
            raise ValueError('Resume requires the same --epochs and --lr as the original run.')
        if checkpoint['device'] != device:
            raise ValueError('Resume requires the same device type (CPU/CUDA).')
        (net.module if isinstance(net, nn.DataParallel) else net).load_state_dict(checkpoint['net'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        best_acc = checkpoint['best_acc']
        start_epoch = checkpoint['epoch'] + 1
        history = checkpoint['history']
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        print(f'==> Resuming at epoch {start_epoch}/{args.epochs - 1}; best accuracy {best_acc:.2f}%')
        # Repair a best file if interruption occurred between last and best saves.
        if checkpoint['is_best']:
            atomic_save(checkpoint, best_path)
    else:
        print('==> New run: no full checkpoint found.')


    config = dict(model='LMFRNetDepthwise' if args.conv == 'depthwise' else 'LMFRNet', conv=args.conv, macs_conv_linear=stats['macs_conv_linear'], block_config=block_config, total_mf_blocks=sum(block_config),
                  growth_rate=growth_rate, num_init_features=32,
                  bottleneck_width=[1, 1, 1, 1], num_classes=100, parameters=param_count,
                  dataset='CIFAR-100', normalization={'mean': [0.5071, 0.4867, 0.4408], 'std': [0.2675, 0.2565, 0.2761]}, epochs=args.epochs, initial_lr=args.lr, seed=args.seed,
                  batch_size=128, test_batch_size=100, optimizer='SGD', momentum=0.9,
                  weight_decay=5e-4, scheduler='CosineAnnealingLR',
                  augmentation=['RandomCrop(32,padding=4)', 'RandomHorizontalFlip', 'Normalize', 'Cutout(1,16)'],
                  gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                  torchvision_version=str(torchvision.__version__),
                  python_version=__import__('sys').version.split()[0],
                  cuda_version=torch.version.cuda, cudnn_benchmark=bool(cudnn.benchmark),
                  workers=args.workers)
    config_path = os.path.join(args.checkpoint_dir, 'experiment_config.json')
    if os.path.exists(config_path):
        with open(config_path, encoding='utf-8') as f:
            saved_config = json.load(f)
        for key in ('dataset', 'num_classes', 'conv', 'epochs', 'initial_lr', 'seed', 'parameters', 'normalization'):
            if saved_config.get(key) != config[key]:
                raise ValueError(f'Existing config differs in {key}; use a new directory.')
    else:
        with open(config_path + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        os.replace(config_path + '.tmp', config_path)

    def write_history():
        path = os.path.join(args.checkpoint_dir, 'history.csv')
        with open(path + '.tmp', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_acc', 'test_loss', 'test_acc', 'lr', 'seconds'])
            writer.writeheader()
            writer.writerows(history)
        os.replace(path + '.tmp', path)

    if history:
        write_history()


    # Training
    def train(epoch):
        print('\nEpoch: %d' % epoch)
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            progress_bar(batch_idx, len(trainloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                         % (train_loss/(batch_idx+1), 100.*correct/total, correct, total))

        return train_loss / len(trainloader), 100. * correct / total


    def test(epoch):
        net.eval()
        test_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(testloader):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

                progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                             % (test_loss/(batch_idx+1), 100.*correct/total, correct, total))

        return test_loss / len(testloader), 100. * correct / total


    end_epoch = min(args.epochs, args.stop_after) if args.stop_after is not None else args.epochs
    for epoch in range(start_epoch, end_epoch):
        started = time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc = train(epoch)
        test_loss, acc = test(epoch)
        scheduler.step()
        is_best = acc > best_acc or not history
        best_acc = max(best_acc, acc)
        elapsed = time.perf_counter() - started
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            test_loss=test_loss, test_acc=acc, lr=lr, seconds=elapsed))
        state = dict(net=(net.module if isinstance(net, nn.DataParallel) else net).state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     epoch=epoch, acc=acc, best_acc=best_acc, is_best=is_best, dataset='CIFAR-100', num_classes=100,
                     epochs=args.epochs, initial_lr=args.lr, device=device, history=history,
                     block_config=block_config, growth_rate=growth_rate, seed=args.seed, conv=args.conv,
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None)
        if os.path.exists(last_path):
            # Keep one earlier full checkpoint without removing the current one.
            import shutil
            shutil.copyfile(last_path, previous_path + '.tmp')
            os.replace(previous_path + '.tmp', previous_path)
        atomic_save(state, last_path)
        if is_best:
            atomic_save(state, best_path)
        write_history()
        print(f'Epoch {epoch + 1}/{args.epochs} | {elapsed:.2f}s | Test {acc:.2f}% | Best {best_acc:.2f}% | Saved last.pth', flush=True)

    print(f'Session finished. Best test accuracy: {best_acc:.2f}%')


if __name__ == "__main__":
    main()
