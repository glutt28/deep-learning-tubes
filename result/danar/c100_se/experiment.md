# LMFRNet + Squeeze-and-Excitation (CIFAR-100)

## Setting

* Platform: Google Colab
* Dataset: CIFAR-100
* Epoch: 200
* Batch size: 128
* Optimizer: SGD (momentum 0,9, weight decay 5e-4)
* Learning rate: 0,1 (cosine annealing)
* Augmentasi: random crop, horizontal flip, Cutout 16
* Seed: 42
* Modul tambahan: SE (reduction 16) setelah tiap transition layer

## Hasil

| Model | Parameter | Akurasi akhir | Akurasi terbaik |
| :--- | :---: | :---: | :---: |
| Baseline | 562.652 | 76,44% | 76,50% |
| Baseline + SE | 615.659 | 76,69% | 76,80% |

Baseline: `result/daffa/cifar100-depthwise/history_original.csv`.

Selisih +0,25 poin dari satu seed, belum cukup untuk menyimpulkan bahwa SE meningkatkan akurasi.

## Menjalankan ulang

Dari root repo:

```bash
uv run --no-sync python LMFRNet/main.py --experiment c100-se --checkpoint-dir ./result/danar/c100_se
```
