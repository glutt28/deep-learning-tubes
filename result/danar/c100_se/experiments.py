"""Eksperimen tambahan LMFRNet di CIFAR-10 / CIFAR-100. Tiap eksperimen mengubah SATU hal dari baseline.

  python experiments.py --exp se            # Squeeze-and-Excitation
  python experiments.py --exp se --dataset cifar100
  python experiments.py --exp cutmix        # CutMix (menggantikan Cutout)
  python experiments.py --exp ls            # label smoothing 0.1
  python experiments.py --exp baseline      # setting sama dengan LMFRNet/main.py

Kalau terputus, jalankan perintah yang sama lagi: otomatis lanjut dari epoch terakhir.
"""
import argparse, csv, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

FIELDS = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "lr", "seconds"]
# (kelas torchvision, jumlah kelas, mean, std)
DATASETS = {
    "cifar10": (torchvision.datasets.CIFAR10, 10, (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": (torchvision.datasets.CIFAR100, 100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction), nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean(dim=(2, 3)))
        return x * w[:, :, None, None]


def add_se(net):
    """Sisipkan SE setelah tiap transition conv (4 titik)."""
    layers = nn.Sequential()
    for name, module in net.features.named_children():
        layers.add_module(name, module)
        if name.startswith("tran_ConvNormRelu"):
            layers.add_module("se_" + name[-1], SEBlock(module.conv.out_channels))
    net.features = layers
    return net


def cutmix(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    h, w = x.shape[2:]
    rh, rw = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, h)
    x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, w)
    x = x.clone()
    x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)  # luas sebenarnya setelah dipotong tepi
    return x, y, y[idx], lam


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=["baseline", "se", "cutmix", "ls"])
    p.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    p.add_argument("--repo", default=".", help="folder repo deep-learning-tubes")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out", default="./runs")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="tes cepat pakai data palsu")
    args = p.parse_args()

    sys.path.insert(0, os.path.join(os.path.abspath(args.repo), "LMFRNet"))
    from OurLMFRNet import LMFRNet
    from util.cutout import Cutout

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    Data, n_classes, MEAN, STD = DATASETS[args.dataset]
    train_tf = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)]
    if args.exp != "cutmix":
        train_tf.append(Cutout(n_holes=1, length=16))
    train_tf, test_tf = T.Compose(train_tf), T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    if args.smoke:
        trainset = torchvision.datasets.FakeData(256, (3, 32, 32), n_classes, transform=train_tf)
        testset = torchvision.datasets.FakeData(100, (3, 32, 32), n_classes, transform=test_tf)
    else:
        trainset = Data(args.data_dir, train=True, download=True, transform=train_tf)
        testset = Data(args.data_dir, train=False, download=True, transform=test_tf)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, num_workers=2)

    net = LMFRNet(num_classes=n_classes)
    if args.exp == "se":
        net = add_se(net)
    net = net.to(device)
    n_params = sum(q.numel() for q in net.parameters())
    print(f"dataset={args.dataset} exp={args.exp} device={device} params={n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if args.exp == "ls" else 0.0)
    eval_criterion = nn.CrossEntropyLoss()  # test_loss selalu CE biasa supaya bisa dibandingkan
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out = os.path.join(args.out, f"{args.dataset}_{args.exp}_seed{args.seed}" + ("_smoke" if args.smoke else ""))
    os.makedirs(out, exist_ok=True)
    last_path, hist_path = os.path.join(out, "last.pth"), os.path.join(out, "history.csv")

    start, best, history = 0, 0.0, []
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"lanjut dari epoch {start}")

    for epoch in range(start, args.epochs):
        t0, lr = time.perf_counter(), opt.param_groups[0]["lr"]
        net.train()
        loss_sum = correct = total = 0
        for x, y in trainloader:
            x, y = x.to(device), y.to(device)
            mix = args.exp == "cutmix" and np.random.rand() < 0.5
            if mix:
                x, ya, yb, lam = cutmix(x, y)
            opt.zero_grad()
            logits = net(x)
            if mix:
                loss = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)
            else:
                loss = criterion(logits, y)
            loss.backward()
            opt.step()

            pred = logits.argmax(1)
            if mix:
                correct += lam * (pred == ya).sum().item() + (1 - lam) * (pred == yb).sum().item()
            else:
                correct += (pred == y).sum().item()
            loss_sum += loss.item(); total += y.size(0)
        train_loss, train_acc = loss_sum / len(trainloader), 100 * correct / total

        net.eval()
        loss_sum = correct = total = 0
        with torch.no_grad():
            for x, y in testloader:
                x, y = x.to(device), y.to(device)
                logits = net(x)
                loss_sum += eval_criterion(logits, y).item()
                correct += (logits.argmax(1) == y).sum().item(); total += y.size(0)
        test_loss, test_acc = loss_sum / len(testloader), 100 * correct / total
        sched.step()

        history.append(dict(zip(FIELDS, [epoch, train_loss, train_acc, test_loss, test_acc, lr,
                                         time.perf_counter() - t0])))
        with open(hist_path, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(history)
        if test_acc > best:
            best = test_acc
            torch.save({"net": net.state_dict(), "acc": best, "epoch": epoch}, os.path.join(out, "best.pth"))
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "history": history}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        print(f"epoch {epoch:3d} | train {train_acc:.2f}% | test {test_acc:.2f}% | best {best:.2f}% "
              f"| {history[-1]['seconds']:.0f}s", flush=True)

    print(f"SELESAI {args.exp}: final={history[-1]['test_acc']:.2f}% best={best:.2f}% params={n_params:,}")


if __name__ == "__main__":
    main()
