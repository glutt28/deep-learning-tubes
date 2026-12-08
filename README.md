# deep-learning-tubes

## Setup & Run (CPU)

### uv

```bash
uv sync
uv run python LMFRNet/main.py
```

### pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python LMFRNet/main.py
```

### Opsi CLI

```bash
python LMFRNet/main.py --data-dir ./data --checkpoint-dir ./checkpoint --lr 0.1
python LMFRNet/main.py --resume
```

### Cek FLOPs & Parameter

```bash
uv run python LMFRNet/OurLMFRNet.py
```

## Attribution

Kode pada direktori [`LMFRNet/`](./LMFRNet) berasal dari repositori [wgqhandsome/LMFRNet](https://github.com/wgqhandsome/LMFRNet) oleh Guangquan Wan dan Lan Yao. Detail atribusi lengkap dan sitasi paper tersedia di [`ATTRIBUTION.md`](./ATTRIBUTION.md).
