# deep-learning-tubes

## Setup & Run

Pilih satu backend sesuai hardware: `cpu`, `cuda` (NVIDIA CUDA 13.2 upstream), `rocm-rdna2` (AMD ROCm 7.2 / gfx1030, Linux), atau `mps` (Apple Silicon, macOS).

### uv

```bash
# 1. Sync (pilih salah satu)
uv sync --extra cpu
uv sync --extra cuda
uv sync --extra rocm-rdna2
uv sync --extra mps
```

```bash
# 2. Run (gunakan --no-sync agar uv tidak me-reset extra yang sudah di-sync,
#    atau sertakan --extra <backend> yang sama)
uv run --no-sync python LMFRNet/main.py
# atau:
uv run --extra rocm-rdna2 python LMFRNet/main.py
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

```bash
python LMFRNet/main.py
```

### Opsi CLI

```bash
python LMFRNet/main.py --data-dir ./data --checkpoint-dir ./checkpoint --lr 0.1
python LMFRNet/main.py --resume
```

### Cek FLOPs & Parameter

```bash
uv run --no-sync python LMFRNet/OurLMFRNet.py
```

## Attribution

Kode pada direktori [`LMFRNet/`](./LMFRNet) berasal dari repositori [wgqhandsome/LMFRNet](https://github.com/wgqhandsome/LMFRNet) oleh Guangquan Wan dan Lan Yao. Detail atribusi lengkap dan sitasi paper tersedia di [`ATTRIBUTION.md`](./ATTRIBUTION.md).
