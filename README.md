# deep-learning-tubes

Reimplementasi dan eksperimen modifikasi **LMFRNet** (*Wan & Yao, Electronics 2024*) pada *dataset* CIFAR-10 dan CIFAR-100 menggunakan PyTorch.

## Dokumentasi

- [`PAPER2CODE.md`](./PAPER2CODE.md) — pemetaan komponen arsitektur, persamaan matematika, *pipeline* pelatihan, serta analisis *gap* antara paper LMFRNet terhadap kode *baseline* asli.
- [`EXPERIMENT.md`](./EXPERIMENT.md) — daftar *preset* `--experiment` (SiLU, *Label Smoothing*, *Depthwise Separable Convolution*, *Squeeze-and-Excitation*, *Growth Rate* `g=16`, dan *Block Config* `[2,3,5,2]`), perintah eksekusi, serta perbandingan hasil dan *trade-off*.
- [`ATTRIBUTION.md`](./ATTRIBUTION.md) — detail atribusi kode *upstream* dan sitasi paper.

## Setup & Run

Pilih satu *backend* sesuai *hardware*: `cpu`, `cuda` (NVIDIA CUDA 13.2 *upstream*), `rocm-rdna2` (AMD ROCm 7.2 / gfx1030, Linux), atau `mps` (Apple Silicon, macOS).

### uv

```bash
# 1. Sync (pilih salah satu)
uv sync --extra cpu
uv sync --extra cuda
uv sync --extra rocm-rdna2
uv sync --extra mps
```

```bash
# 2. Run (gunakan --no-sync agar uv memakai extra yang sudah di-sync)
uv run --no-sync python LMFRNet/main.py
```

### pip

```bash
python -m venv .venv
source .venv/bin/activate
```

```bash
# Pilih salah satu:
pip install -r requirements.txt             # CPU
pip install -r requirements-cuda.txt        # NVIDIA CUDA 13.2 upstream
pip install -r requirements-rocm-rdna2.txt  # AMD ROCm 7.2 / RDNA2 (Linux)
pip install -r requirements-mps.txt         # Apple Silicon MPS (macOS)
```

```bash
python LMFRNet/main.py
```

### Opsi CLI

```bash
python LMFRNet/main.py --data-dir ./data --checkpoint-dir ./checkpoint --lr 0.1
python LMFRNet/main.py --resume
python LMFRNet/main.py --list-experiments
```

### Cek FLOPs & Parameter

```bash
uv run --no-sync python LMFRNet/OurLMFRNet.py
```

## Struktur Repositori

- [`LMFRNet/`](./LMFRNet) — implementasi *baseline* (`OurLMFRNet.py`, `main.py`, `util/`, `utils.py`), modul eksperimen (`experiments/`), dan skrip visualisasi (`plot_results.py`).
- [`result/`](./result) — artefak hasil pelatihan (`history.csv`, `summary.json`, *checkpoint*, *notebook*, dan grafik).

## Attribution

Kode pada direktori [`LMFRNet/`](./LMFRNet) berasal dari repositori [wgqhandsome/LMFRNet](https://github.com/wgqhandsome/LMFRNet) oleh Guangquan Wan dan Lan Yao. Detail atribusi lengkap dan sitasi paper tersedia di [`ATTRIBUTION.md`](./ATTRIBUTION.md).
