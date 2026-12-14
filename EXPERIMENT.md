# Eksperimen LMFRNet

Dokumentasi seluruh eksperimen modifikasi **LMFRNet** (*Wan & Yao, Electronics 2024*) pada dataset **CIFAR-10** dan **CIFAR-100**.

Arsitektur baseline paper pada [`LMFRNet/OurLMFRNet.py`](./LMFRNet/OurLMFRNet.py) dipertahankan tetap bersih, sedangkan seluruh modifikasi arsitektur dan template preset terpusat secara modular di [`LMFRNet/experiments/`](./LMFRNet/experiments):

* [`LMFRNet/experiments/presets.py`](./LMFRNet/experiments/presets.py) — daftar template `--experiment`
* [`LMFRNet/experiments/depthwise.py`](./LMFRNet/experiments/depthwise.py) — modifier `DepthwiseSeparableConv` pada cabang 3×3 `MMConv`
* [`LMFRNet/experiments/se.py`](./LMFRNet/experiments/se.py) — modifier `SEBlock` (Squeeze-and-Excitation) setelah tiap *transition layer*
* [`LMFRNet/plot_results.py`](./LMFRNet/plot_results.py) — script visualisasi terpisah dari output teks (`history.csv`, `summary.json`, `class_accuracy.csv`)

---

## Daftar Eksperimen & Cara Menjalankan

Semua eksperimen dijalankan melalui satu entrypoint [`LMFRNet/main.py`](./LMFRNet/main.py) menggunakan environment `uv` yang sudah di-sync (lihat [`README.md`](./README.md)).

### Melihat Semua Preset
```bash
uv run --no-sync python LMFRNet/main.py --list-experiments
```

### Menjalankan Eksperimen Utama

| Eksperimen | Deskripsi Singkat | Perintah |
| :--- | :--- | :--- |
| **CIFAR-10 Baseline** | ReLU, standard conv, `g=24`, Cutout 16px | `uv run --no-sync python LMFRNet/main.py --experiment c10-baseline` |
| **CIFAR-10 SiLU** | Ganti seluruh 77 aktivasi ReLU → SiLU | `uv run --no-sync python LMFRNet/main.py --experiment c10-silu` |
| **CIFAR-100 Baseline** | ReLU, standard conv, `g=24` (`Cutout=8px`; tambahkan `--cutout-length 16` untuk baseline 16px) | `uv run --no-sync python LMFRNet/main.py --experiment c100-baseline` |
| **CIFAR-100 Label Smoothing (Exp A)** | ReLU + `label_smoothing=0.1` (eval loss tetap unsmoothed) | `uv run --no-sync python LMFRNet/main.py --experiment c100-ls` |
| **CIFAR-100 SiLU (Exp B)** | Full SiLU pada CIFAR-100 | `uv run --no-sync python LMFRNet/main.py --experiment c100-silu` |
| **CIFAR-100 SiLU + LS (Exp C)** | Kombinasi Full SiLU + `label_smoothing=0.1` | `uv run --no-sync python LMFRNet/main.py --experiment c100-silu-ls` |
| **CIFAR-100 Depthwise** | Ganti 3×3 `MMConv` → Depthwise Separable Conv (`Cutout=16`) | `uv run --no-sync python LMFRNet/main.py --experiment c100-depthwise` |
| **CIFAR-100 SE** | Sisipkan Squeeze-and-Excitation (`reduction=16`) di 4 transition layer | `uv run --no-sync python LMFRNet/main.py --experiment c100-se` |
| **CIFAR-100 Growth Rate `g=16`** | Perkecil `growth_rate` dari `[24]*4` → `[16]*4` | `uv run --no-sync python LMFRNet/main.py --experiment c100-gr16 --seed 0` |
| **CIFAR-100 Block Config `[2,3,5,2]`** | Kurangi kedalaman dari `[3,4,8,3]` (18 blok) → `[2,3,5,2]` (12 blok) | `uv run --no-sync python LMFRNet/main.py --experiment c100-bc2352 --seed 0` |

### Override & Kombinasi Flag
Setiap flag granular (`--dataset`, `--conv`, `--act`, `--growth-rate`, `--block-config`, `--se` / `--no-se`, `--label-smoothing`, `--cutout-length`, `--epochs`, `--seed`, `--checkpoint-dir`, `--resume`, `--plot`) dapat meng-override preset atau dikombinasikan langsung:

```bash
# Contoh kombinasi Depthwise + SE + SiLU + Label Smoothing
uv run --no-sync python LMFRNet/main.py --experiment c100-depthwise --se --act silu --label-smoothing 0.1 --plot

# Melanjutkan training dari checkpoint terakhir (memuat state model, optimizer, scheduler)
uv run --no-sync python LMFRNet/main.py --experiment c100-se --checkpoint-dir ./checkpoint-c100-se --resume

# Generate grafik & tabel perbandingan dari output teks (history.csv, summary.json, class_accuracy.csv)
uv run --no-sync python LMFRNet/plot_results.py ./result/varasina/c100_expB_silu ./result/varasina/c100_expC_silu_ls01
```

---

## Ringkasan Hasil Eksperimen

Seluruh eksperimen dilatih selama **200 epoch** dengan **SGD** (`lr=0.1`, `momentum=0.9`, `weight_decay=5e-4`, `CosineAnnealingLR`, `batch_size=128`).

### 1. CIFAR-10

| Eksperimen | Params | FLOPs | Best Test Top-1 | Final Train Acc | Artefak |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline ReLU (run 1) | 520,802 | 53.42M | **94.97%** | 97.66% | [`result/daffa/`](./result/daffa) |
| Baseline ReLU (run 2) | 520,802 | 53.42M | 94.94% | 97.80% | [`result/varasina/09-12-2026_01-47/`](./result/varasina/09-12-2026_01-47) |
| Full SiLU | 520,802 | 53.42M | 93.82% | 95.04% | [`result/varasina/13-12-2026_10-28_silu/`](./result/varasina/13-12-2026_10-28_silu) |

### 2. CIFAR-100

| Eksperimen | Cutout | Params | FLOPs / MACs | Best Test Top-1 | Test Top-5 | Artefak |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *Target Paper (Wan & Yao, 2024)* | — | 562,652 | 53.46M FLOPs | *75.82%* | — | — |
| Baseline ReLU (`g=24`) | 16px | 562,652 | 53.46M FLOPs | 76.50% | 94.45% | [`result/nadya/c100_baseline/`](./result/nadya/c100_baseline) |
| **Squeeze-and-Excitation (`r=16`)** | 16px | 615,659 (+9.4%) | — | **76.80%** | — | [`result/danar/c100_se/`](./result/danar/c100_se) |
| **Label Smoothing (`0.1`) — Exp A** | 8px | 562,652 (0%) | 53.46M FLOPs | 75.96% | 93.05% | [`result/mathew/label-smoothing/`](./result/mathew/label-smoothing) |
| **Depthwise Separable 3×3** | 16px | 531,224 (−5.6%) | 43.73M MACs (−15.7%) | 75.84% | — | [`result/daffa/cifar100-depthwise/`](./result/daffa/cifar100-depthwise) |
| **Full SiLU + LS (`0.1`) — Exp C** | 8px | 562,652 (0%) | 53.46M FLOPs | 75.51% | 93.61% | [`result/varasina/c100_expC_silu_ls01/`](./result/varasina/c100_expC_silu_ls01) |
| **Block Config `[2,3,5,2]`** | 16px | 292,292 (−48.1%) | 31.06M FLOPs (−41.9%) | 75.41% | 94.14% | [`result/daffa/c100_bc2352/`](./result/daffa/c100_bc2352) |
| **Growth Rate `g=16`** | 16px | **281,412 (−50.0%)** | **27.98M FLOPs (−47.7%)** | 75.00% | 93.91% | [`result/nadya/c100_gr16/`](./result/nadya/c100_gr16) |
| **Full SiLU — Exp B** | 8px | 562,652 (0%) | 53.46M FLOPs | 74.89% | 93.61% | [`result/varasina/c100_expB_silu/`](./result/varasina/c100_expB_silu) |

> **Catatan perbandingan:** Kelompok eksperimen `Exp A / B / C` memakai `Cutout(1, 8)` (standar DeVries & Taylor untuk CIFAR-100), sedangkan kelompok `Baseline ReLU / Depthwise / SE / bc2352 / g=16` memakai `Cutout(1, 16)`. Seluruh hasil CIFAR-100 melampaui ambang 95% target paper (`72.03%`).

---

## Highlight Keunggulan & Trade-off

### 1. Squeeze-and-Excitation (`c100-se`)
* **Keunggulan:** Mencapai **Top-1 tertinggi (`76.80%`)** pada CIFAR-100 (+0.30 poin atas baseline `76.50%`) dengan integrasi non-intrusif di 4 *transition layer*.
* **Trade-off:** Menambah **+9.4% parameter** (`562K → 615K`), dan selisih +0.25–0.30 poin dari satu seed relatif tipis secara statistik.

### 2. Label Smoothing (`c100-ls` & `c100-silu-ls`)
* **Keunggulan:** **0 tambahan parameter dan 0 tambahan FLOPs/latensi inferensi**. Melampaui target paper pada ReLU (`75.96%` vs `75.82%`) dan mengangkat performa SiLU secara jelas (+0.62 poin dari `74.89%` → `75.51%`) sekaligus menurunkan *unsmoothed test loss* (`0.964`).
* **Trade-off:** Efeknya paling terasa pada dataset banyak kelas *fine-grained* (CIFAR-100) untuk meredam *overconfidence*; pada nilai smoothing terlalu besar berisiko membatasi ketajaman batas kelas.

### 3. Block Config `[2,3,5,2]` (`c100-bc2352`)
* **Keunggulan:** **Kompresi kedalaman paling seimbang** — memangkas **−48.1% parameter** (`562K → 292K`) dan **−41.9% FLOPs** (`53.46M → 31.06M`), namun mencatat **latensi terendah (`6.37 ms` bs=1 vs `8.38 ms` baseline & `18.86 ms` `g=16`)**, throughput tertinggi (`14,136 img/s`), kalibrasi lebih baik (ECE `5.76%` vs `6.99%`), serta **Top-1 (`75.41%`) & Top-5 (`94.14%`) lebih tinggi daripada `g=16`** pada anggaran parameter yang hampir sama.
* **Trade-off:** Top-1 turun **−1.09 poin** dibanding baseline Cutout-16 (`76.50%`) karena kapasitas blok yang berkurang dari 18 menjadi 12 blok.

### 4. Growth Rate `g=16` (`c100-gr16`)
* **Keunggulan:** **Parameter & FLOPs terkecil secara absolut** — memangkas **−50.0% parameter** (`0.563M → 0.281M`) dan **−47.7% FLOPs** (`53.46M → 27.98M`), memperkecil *generalization gap*, serta menghasilkan kalibrasi terbaik (**ECE turun `6.99% → 5.48%`**).
* **Trade-off:** Top-1 turun **−1.50 poin** (`76.50% → 75.00%`, signifikan secara uji McNemar `p=0.0001`), dan latensi `bs=1` lebih tinggi (`18.86 ms`) dibanding mengurangi jumlah blok (`bc2352`) karena jumlah lapisan sekuensial tetap 18 blok.

### 5. Depthwise Separable Convolution (`c100-depthwise`)
* **Keunggulan:** Menurunkan **MACs konvolusi/linear sebesar −15.7%** (`51.85M → 43.73M`) dan **parameter −5.6%** (`562K → 531K`) sambil tetap menjaga akurasi di atas target paper (`75.84%` vs `75.82%`).
* **Trade-off:** Top-1 turun tipis **−0.66 poin** dibanding baseline Cutout-16 (`76.50%`), dan waktu wall-clock per epoch di GPU sedikit lebih lambat (`45.7s` vs `41.1s`) karena operasi depthwise + pointwise yang lebih terpecah (*memory-bound*).

### 6. Aktivasi Full SiLU (`c10-silu`, `c100-silu`, `c100-silu-ls`)
* **Keunggulan:** **0 tambahan parameter**; pada CIFAR-100 mencatat **Top-5 tinggi (`93.61%`)** dan *test loss* lebih rendah (`0.964` saat digabung LS vs `0.992` pada ReLU+LS), menunjukkan kalibrasi probabilitas yang lebih halus.
* **Trade-off:** Penggantian penuh seluruh 77 lapisan ke SiLU tanpa *re-tuning* hyperparameter bawaan ReLU (`lr=0.1`, `weight_decay=5e-4`) menurunkan Top-1 di CIFAR-10 (`93.82%` vs `94.94%`, *underfitting* dengan `train_acc` `95.04%` vs `97.80%`) dan sedikit di bawah ReLU pada CIFAR-100 (`74.89%`), serta menambah sedikit overhead komputasi sigmoid (+3–5% waktu/epoch).
