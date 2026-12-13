# Eksperimen LMFRNet: Memperkecil Growth Rate (g=16)

Eksperimen tambahan pada reproduksi **LMFRNet** (Wan & Yao, *Electronics* 2024, 13, 129).
Pertanyaannya sederhana: kalau MF block dibuat lebih tipis sampai jumlah parameter turun
sekitar setengahnya, seberapa banyak akurasi yang hilang?

## Ide

Pada baseline, `growth_rate = [24, 24, 24, 24]`. Di eksperimen ini semua stage diganti
menjadi `growth_rate = [16, 16, 16, 16]`. Arsitektur lain tidak diubah
(`block_config` tetap, jumlah kelas 100).

## Hasil (CIFAR-100)

| Model | Params (M) | FLOPs (M) | Top-1 (%) | Top-5 (%) | ECE (%) | Throughput (img/s) |
|---|---|---|---|---|---|---|
| Baseline (g=24) | 0.563 | 53.46 | 76.50 | 94.45 | 6.99 | 10.274 |
| **g=16** | **0.281** | **27.98** | 75.00 | 93.91 | 5.48 | 13.563 |

- Top-1 yang dilaporkan adalah *best test accuracy*. Akurasi di epoch terakhir:
  baseline 76.44%, g=16 74.83%.
- Parameter turun sekitar 50%, FLOPs turun sekitar 48%, sementara Top-1 hanya turun 1.50 poin.
- Uji McNemar terhadap baseline menghasilkan p = 0.0001, jadi selisih prediksinya
  signifikan secara statistik.
- ECE g=16 justru lebih rendah dari baseline (5.48% vs 6.99%).

Tabel lengkap ada di [`results/comparison.csv`](results/comparison.csv).

![Akurasi vs jumlah parameter](results/acc_vs_params.png)

## Kurva training

![Kurva training](results/curves.png)

- **Akurasi:** kedua model berimpit sampai sekitar epoch 125, lalu baseline mulai
  unggul. Di akhir training, train acc baseline sekitar 93% dan g=16 sekitar 86%.
- **Loss:** test loss akhir hampir sama (sekitar 0.86 untuk baseline dan 0.91 untuk g=16),
  tetapi train loss baseline jauh lebih rendah (sekitar 0.27 vs 0.49).
- **Generalization gap (train acc - test acc):** gap baseline naik tajam setelah epoch 150
  sampai sekitar 17 poin, sedangkan g=16 naik lebih pelan sampai sekitar 11.5 poin.
  Jadi baseline lebih overfit. Tetapi train acc g=16 juga lebih rendah, yang menunjukkan
  kapasitas model yang lebih kecil ikut membatasi hasilnya.

## Perubahan akurasi per kelas

![Selisih akurasi per kelas](results/per_class_delta.png)

Grafik ini menunjukkan 10 kelas yang paling naik dan 10 yang paling turun (g=16 dikurangi baseline).
Kelas yang naik paling banyak: `woman` dan `shark` (+11 poin). Yang turun paling banyak:
`otter` (-11) dan `sweet_pepper` (-9). Polanya campur: beberapa kelas membaik meski
modelnya lebih kecil, dan tidak ada satu kelompok kelas (misalnya hewan kecil) yang
turun secara konsisten.

> Tiap kelas di test set CIFAR-100 hanya punya 100 gambar, jadi selisih 1 poin = 1 gambar.
> Selisih per kelas di grafik ini cukup berisik dan sebaiknya tidak ditafsirkan terlalu jauh.

## Setup training

| | |
|---|---|
| Dataset | CIFAR-100 (50k train / 10k test) |
| Optimizer | SGD, lr 0.1, momentum 0.9, weight decay 5e-4 |
| Scheduler | CosineAnnealingLR, T_max = 200 |
| Epoch | 200 |
| Batch size | 128 (train), 100 (test) |
| Augmentation | RandomCrop (padding 4), HorizontalFlip, Cutout (1 hole, length 16) |
| Seed | 0 |
| Platform | Google Colab, GPU NVIDIA T4 |

> Training sempat terputus dan dilanjutkan dari checkpoint di epoch 106, jadi urutan
> random augmentation setelah titik itu tidak persis sama dengan run yang tidak terputus.


## Cara menjalankan

1. Buka `notebooks/LMFRNet_eksp.ipynb` di Google Colab dan upload `OurLMFRNet.py` ke runtime.
2. Pastikan konfigurasinya:
   ```python
   EXP = 'gr16'
   GROWTH = [16, 16, 16, 16]
   RESUME = False
   ```
3. Jalankan semua sel. Hasil disimpan ke Google Drive di folder `lmfrnet_c100_gr16`.

Dependensi: `torch`, `torchvision`, `thop`.

## Memakai bobot terlatih

```python
import torch
from models.OurLMFRNet import LMFRNet

net = LMFRNet(growth_rate=[16, 16, 16, 16], num_classes=100)
ckpt = torch.load('results/gr16/best_gr16.pth', map_location='cpu')
net.load_state_dict(ckpt['net'] if 'net' in ckpt else ckpt)
net.eval()
```

## Referensi

Wan & Yao, *LMFRNet*, Electronics 2024, 13, 129.