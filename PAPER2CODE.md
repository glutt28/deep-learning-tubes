# Paper-to-Code Mapping: LMFRNet (Implementasi Baseline Asli)

Dokumen ini memetakan secara menyeluruh setiap pernyataan teknis pada paper ***LMFRNet: A Lightweight Convolutional Neural Network Model for Image Analysis*** karya Guangquan Wan dan Lan Yao (*Electronics* 2024, 13(1), 129; [Halaman Paper MDPI](https://www.mdpi.com/2079-9292/13/1/129); DOI: `10.3390/electronics13010129`) terhadap implementasi **baseline asli** pada repositori ([Repositori Upstream Resmi](https://github.com/wgqhandsome/LMFRNet)).

> **Ruang Lingkup Baseline:** Pemetaan ini dibatasi secara ketat pada konfigurasi **baseline asli paper** (`act='relu'`, `conv='standard'`, `growth_rate=[24, 24, 24, 24]`, `block_config=[3, 4, 8, 3]`, `num_init_features=32`, `bottleneck_width=[1, 1, 1, 1]`, `label_smoothing=0.0`, `se=False`) dan tidak mencakup modul eksperimen tambahan di `LMFRNet/experiments/`.

## Peta File Baseline

| File | Peran dalam Implementasi Baseline |
| :--- | :--- |
| [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) | Definisi arsitektur lengkap: `StemBlock`, `ConvNormAct` (`ConvNormRelu`), `MMConv` (MF Block), `MMBlock`, `LMFRNet`, inisialisasi bobot (`_initialize_weights`), serta profiler FLOPs dan jumlah parameter (`thop`). |
| [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) | Pipeline dataset (`CIFAR-10` dan `CIFAR-100`), augmentasi data, training loop, evaluasi Top-1 Accuracy, optimizer `SGD`, scheduler `CosineAnnealingLR`, dan penyimpanan checkpoint terbaik. |
| [LMFRNet/util/cutout.py](https://www.google.com/search?q=LMFRNet%2Futil%2Fcutout.py) | Implementasi augmentasi regularisasi spasial `Cutout`. |
| [LMFRNet/utils.py](https://www.google.com/search?q=LMFRNet%2Futils.py) | Utilitas komputasi statistik `mean` dan `std` dataset (`get_mean_and_std`) serta progress bar. |
| [LMFRNet/README.md](https://www.google.com/search?q=LMFRNet%2FREADME.md) | Dokumentasi resmi yang menyatakan `main.py` sebagai program utama eksekusi. |

## 1. Komponen Dasar CNN (Section 2.1, Hal. 3–4)

### 1.1 Convolutional Layer

- **Pernyataan di Paper (Sec. 2.1):** Operasi konvolusi 2D mengekstraksi fitur lokal dengan menggeser kernel bobot di atas feature map input.
- **Representasi Matematika:**

  Untuk satu channel input tanpa bias sebagaimana ditulis di paper:

  $$y(i, j) = \sum_{m} \sum_{n} x(i + m, j + n)\, w(m, n)$$

  Dalam bentuk umum multi-channel 2D pada PyTorch dengan ukuran kernel $k_h \times k_w$, stride $s$, dan padding $p$:

  $$Y[c_{\text{out}}, i, j] = b[c_{\text{out}}] + \sum_{c_{\text{in}}=0}^{C_{\text{in}}-1} \sum_{m=0}^{k_h - 1} \sum_{n=0}^{k_w - 1} X[c_{\text{in}},\, i \cdot s + m - p,\, j \cdot s + n - p]\, W[c_{\text{out}}, c_{\text{in}}, m, n]$$

  Dimensi spasial output ditentukan oleh:

  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k_h}{s} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2p - k_w}{s} \right\rfloor + 1$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`StemBlock`, `ConvNormAct`)
- **Kode Koresponden:**

```python
# Pada StemBlock (bias=True secara default):
nn.Conv2d(
    in_channels=num_input_channels,
    out_channels=num_init_features,
    kernel_size=3,
    stride=1,
    padding=1,
)

# Pada ConvNormAct (bias=False karena langsung diikuti BatchNorm2d):
self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
```

### 1.2 Average Pooling

- **Pernyataan di Paper (Sec. 2.1):** Menghitung nilai rata-rata pada setiap jendela spasial untuk menurunkan resolusi feature map sekaligus menjaga informasi latar belakang.
- **Representasi Matematika:**

  Untuk jendela $2 \times 2$ dengan stride $s = 2$:

  $$Y[c, i, j] = \frac{1}{4} \sum_{m=0}^{1} \sum_{n=0}^{1} X[c,\, 2i + m,\, 2j + n]$$

  dengan transformasi ukuran spasial $(H, W) \mapsto \left(\frac{H}{2}, \frac{W}{2}\right)$.

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`LMFRNet.__init__`, layer `tran_pool1`, `tran_pool2`, `tran_pool3`)
- **Kode Koresponden:**

```python
if i != len(block_config) - 1:
    self.features.add_module(
        'tran_pool%d' % (i + 1),
        nn.AvgPool2d(kernel_size=2, stride=2),
    )
```

### 1.3 Global Average Pooling (GAP)

- **Pernyataan di Paper (Sec. 2.1 & Sec. 2.2):** Memadatkan seluruh dimensi spasial $H \times W$ pada setiap channel menjadi satu nilai skalar sehingga menghasilkan vektor fitur berdimensi tetap tanpa menambah parameter terlatih.
- **Representasi Matematika:**

  Untuk feature map akhir $F \in \mathbb{R}^{B \times C \times H \times W}$:

  $$z[b, c] = \frac{1}{H \cdot W} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} F[b, c, i, j], \quad \mathbf{z} \in \mathbb{R}^{B \times C}$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`LMFRNet.forward`)
- **Kode Koresponden:**

```python
out = F.avg_pool2d(
    features,
    kernel_size=(features.size(2), features.size(3)),
).view(features.size(0), -1)
```

### 1.4 Batch Normalization

- **Pernyataan di Paper (Sec. 2.1):** Menormalkan distribusi aktivasi per mini-batch untuk menstabilkan proses training, mempercepat konvergensi, dan mengurangi overfitting.
- **Representasi Matematika:**

  Untuk setiap channel $c$ pada mini-batch $\mathcal{B}$:

  $$\mu_{\mathcal{B}, c} = \frac{1}{m} \sum_{k=1}^{m} x_{k,c}, \quad \sigma_{\mathcal{B}, c}^2 = \frac{1}{m} \sum_{k=1}^{m} (x_{k,c} - \mu_{\mathcal{B}, c})^2$$

  $$\text{BN}(x_{k,c}) = \gamma_c \frac{x_{k,c} - \mu_{\mathcal{B}, c}}{\sqrt{\sigma_{\mathcal{B}, c}^2 + \epsilon}} + \beta_c$$

  dengan $\gamma_c$ (scale) dan $\beta_c$ (shift) sebagai parameter terlatih, serta $\epsilon > 0$ sebagai konstanta stabilitas numerik.

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`StemBlock`, `ConvNormAct`)
- **Kode Koresponden:**

```python
# Di StemBlock:
nn.BatchNorm2d(num_init_features)

# Di ConvNormAct:
self.norm = nn.BatchNorm2d(out_channels)
```

### 1.5 ReLU Activation

- **Pernyataan di Paper (Sec. 2.1):** Memperkenalkan non-linearitas dengan memotong nilai negatif menjadi nol dan mempertahankan nilai positif secara linear.
- **Representasi Matematika:**

  $$y(x) = \text{ReLU}(x) = \max(0, x) = \begin{cases} x, & x > 0 \\ 0, & x \le 0 \end{cases}$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`_make_activation`, `StemBlock`, `ConvNormAct`)
- **Kode Koresponden:**

```python
# Baseline menggunakan act='relu' -> nn.ReLU(inplace=True)
# Pada StemBlock:
_make_activation(act)

# Pada ConvNormAct (dengan alias baseline ConvNormRelu = ConvNormAct):
self.act = _make_activation(act)
```

### 1.6 Filter Concatenation

- **Pernyataan di Paper (Sec. 2.1 & Sec. 2.2):** Menggabungkan output feature map dari beberapa layer konvolusi sepanjang sumbu channel menjadi satu tensor gabungan sehingga fitur multi-skala dapat digunakan ulang secara langsung.
- **Representasi Matematika:**

  Untuk tensor $T_1 \in \mathbb{R}^{B \times C_1 \times H \times W}, \dots, T_K \in \mathbb{R}^{B \times C_K \times H \times W}$:

  $$Z = \text{Concat}_{\text{dim}=1}(T_1, T_2, \dots, T_K) \in \mathbb{R}^{B \times \left(\sum_{k=1}^{K} C_k\right) \times H \times W}$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`MMConv.forward`)
- **Kode Koresponden:**

```python
z = torch.cat([x, y1, y2, y3], 1)
```

### 1.7 Fully Connected (FC) Layer

- **Pernyataan di Paper (Sec. 2.1 & Sec. 2.2):** Memetakan vektor fitur hasil GAP ke ruang logit berdimensi jumlah kelas untuk klasifikasi akhir.
- **Representasi Matematika:**

  $$\mathbf{o} = \mathbf{W}\mathbf{z} + \mathbf{b}, \quad \mathbf{W} \in \mathbb{R}^{K \times C_{\text{final}}},\; \mathbf{z} \in \mathbb{R}^{C_{\text{final}}},\; \mathbf{b} \in \mathbb{R}^{K}$$

  dengan $C_{\text{final}} = 464$, dan $K = 10$ (CIFAR-10) atau $K = 100$ (CIFAR-100).

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`LMFRNet.__init__`, `LMFRNet.forward`)
- **Kode Koresponden:**

```python
# Inisialisasi pada LMFRNet.__init__:
self.classifier = nn.Linear(num_features, num_classes)
self.add_module('fc', self.classifier)

# Pemanggilan pada LMFRNet.forward:
out = self.classifier(out)
```

## 2. Arsitektur LMFRNet: 6 Stage & MF Block (Section 2.2, Fig. 1, Table 1, Section 4.3)

### 2.1 Input Tensor

- **Pernyataan di Paper (Sec. 2.2, Hal. 4 & Fig. 1a):** Citra input berwarna RGB direpresentasikan sebagai tensor 3D berukuran $3 \times 32 \times 32$ (3 channel, tinggi 32, lebar 32).
- **Representasi Matematika:**

  $$X_{\text{in}} \in \mathbb{R}^{B \times 3 \times 32 \times 32}$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`LMFRNet.__init__` dan blok `__main__`)
- **Kode Koresponden:**

```python
# Input 3 channel pada Stage 1 (StemBlock):
self.features = nn.Sequential(OrderedDict([
    ('stemBlock', StemBlock(3, num_init_features, act=act)),
]))

# Ukuran input contoh pada blok profiler __main__:
input_shape = (1, 3, 32, 32)
```

### 2.2 Stage 1 — Stem Block (Sec. 2.2, Fig. 1b atas, Table 1)

- **Pernyataan di Paper (Sec. 2.2, Hal. 4):** Stage 1 menerapkan konvolusi 2D berukuran $3 \times 3$, `stride = 1`, `padding = 1`, diikuti Batch Normalization dan ReLU untuk memproyeksikan 3 channel RGB menjadi 32 feature map berdimensi $32 \times 32$.
- **Representasi Matematika:**

  $$F_1 = \text{ReLU}\!\left(\text{BN}\!\left(\text{Conv}_{3\times 3,\, s=1,\, p=1}(X_{\text{in}})\right)\right) \in \mathbb{R}^{B \times 32 \times 32 \times 32}$$

  Verifikasi dimensi spasial: $H_1 = \left\lfloor \frac{32 + 2(1) - 3}{1} \right\rfloor + 1 = 32$.

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`StemBlock`)
- **Kode Koresponden:**

```python
class StemBlock(nn.Module):
    def __init__(self, num_input_channels, num_init_features, act='relu'):
        super(StemBlock, self).__init__()
        self.stemConv = nn.Sequential(
            nn.Conv2d(
                in_channels=num_input_channels,
                out_channels=num_init_features,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(num_init_features),
            _make_activation(act),  # baseline: nn.ReLU(inplace=True)
        )

    def forward(self, x):
        out2 = self.stemConv(x)
        return out2
```

### 2.3 MF Block / Multi-Feature Block (Sec. 2.2 Fig. 1d & Sec. 4.3 Fig. 7a)

- **Pernyataan di Paper:**
  - *Section 2.2 (Hal. 4–5):* MF Block terdiri dari satu konvolusi $1 \times 1$ yang diikuti tiga konvolusi $3 \times 3$ berurutan **tanpa residual block**, lalu menggabungkan input $X$ bersama seluruh output cabang konvolusi $3 \times 3$ ($Y_1, Y_2, Y_3$).
  - *Section 4.3 (Hal. 10 & Fig. 7a):* Jumlah channel keluaran berturut-turut adalah **12** (konvolusi $1 \times 1$), **12** (konvolusi $3 \times 3$ pertama), **6** (konvolusi $3 \times 3$ kedua), dan **6** (konvolusi $3 \times 3$ ketiga). Setiap melewati satu MF Block, jumlah channel bertambah $12 + 6 + 6 = 24$.
- **Representasi Matematika:**

  Misalkan $\Phi_{k \times k}^{(c_{\text{out}})}(\cdot) \equiv \text{ReLU}(\text{BN}(\text{Conv}_{k \times k, c_{\text{out}}}(\cdot)))$. Dengan growth rate $g = 24$ dan bottleneck width $w_b = 1$:

  $$C_{\text{inter}} = \left\lfloor \frac{g \cdot w_b}{2} \right\rfloor = 12, \qquad C_{\text{branch}} = \left\lfloor \frac{g}{4} \right\rfloor = 6$$

  Aliran tensor di dalam satu MF Block untuk input $X \in \mathbb{R}^{B \times C_{\text{in}} \times H \times W}$:

  $$Y_0 = \Phi_{1 \times 1,\, p=0}^{(12)}(X) \in \mathbb{R}^{B \times 12 \times H \times W}$$

  $$Y_1 = \Phi_{3 \times 3,\, p=1}^{(12)}(Y_0) \in \mathbb{R}^{B \times 12 \times H \times W}$$

  $$Y_2 = \Phi_{3 \times 3,\, p=1}^{(6)}(Y_1) \in \mathbb{R}^{B \times 6 \times H \times W}$$

  $$Y_3 = \Phi_{3 \times 3,\, p=1}^{(6)}(Y_2) \in \mathbb{R}^{B \times 6 \times H \times W}$$

  $$Y = \text{Concat}_{\text{dim}=1}(X, Y_1, Y_2, Y_3) \in \mathbb{R}^{B \times (C_{\text{in}} + 24) \times H \times W}$$

  Perhatikan bahwa receptive field efektif dari $Y_1, Y_2, Y_3$ berturut-turut adalah $3 \times 3$, $5 \times 5$, dan $7 \times 7$, sehingga penggabungannya menangkap representasi fitur multi-skala secara bersamaan.

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`ConvNormAct`, `MMConv`)
- **Kode Koresponden:**

```python
class ConvNormAct(nn.Module):
    def __init__(self, in_channels, out_channels, act='relu', **kwargs):
        super(ConvNormAct, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = _make_activation(act)  # baseline: nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class MMConv(nn.Module):
    def __init__(self, num_input_features, growth_rate, bottleneck_width, act='relu'):
        super(MMConv, self).__init__()
        inter_channel = int(growth_rate * bottleneck_width / 2)  # 24 * 1 / 2 = 12
        growth_branch = int(growth_rate / 4)                     # 24 / 4 = 6
        self.branch11 = ConvNormAct(
            num_input_features, inter_channel, act=act, kernel_size=1
        )
        self.branch33a = ConvNormAct(
            inter_channel, inter_channel, act=act, kernel_size=3, padding=1
        )
        self.branch33b = ConvNormAct(
            inter_channel, growth_branch, act=act, kernel_size=3, padding=1
        )
        self.branch33c = ConvNormAct(
            growth_branch, growth_branch, act=act, kernel_size=3, padding=1
        )

    def forward(self, x):
        y0 = self.branch11(x)
        y1 = self.branch33a(y0)
        y2 = self.branch33b(y1)
        y3 = self.branch33c(y2)
        z = torch.cat([x, y1, y2, y3], 1)
        return z
```

### 2.4 Stages 2–5 — Tumpukan MF Block & Transition Layers (Sec. 2.2, Fig. 1c, Table 1)

- **Pernyataan di Paper (Sec. 2.2, Hal. 4–5 & Table 1):**
  - Jumlah MF Block yang ditumpuk pada Stage 2, 3, 4, dan 5 berturut-turut adalah $\mathbf{L} = [3, 4, 8, 3]$.
  - Setelah rangkaian MF Block pada setiap stage, feature map dilewatkan melalui konvolusi $1 \times 1$ (stride 1) dan Average Pooling $2 \times 2$ (stride 2), **kecuali Stage 5** yang hanya menggunakan konvolusi $1 \times 1$ tanpa Average Pooling $2 \times 2$.
- **Representasi Matematika:**

  Untuk stage $s \in \{2, 3, 4, 5\}$ dengan indeks $i = s - 2 \in \{0, 1, 2, 3\}$, jumlah layer $L_i \in \{3, 4, 8, 3\}$, dan growth rate $g_i = 24$:

  - Di dalam `MMBlock`, layer ke-$\ell$ ($\ell = 0, \dots, L_i - 1$) menerima channel input:

    $$C_{\text{in}}^{(i, \ell)} = C_{s-1} + \ell \cdot g_i$$

  - Setelah $L_i$ blok MF selesai, total channel stage $s$ menjadi:

    $$C_s = C_{s-1} + L_i \cdot g_i$$

  - Layer transisi pada stage $s$:

    $$F_s = \begin{cases} \text{AvgPool}_{2\times 2,\, s=2}\!\left(\Phi_{1\times 1,\, s=1,\, p=0}^{(C_s)}\!\left(\text{MMBlock}_i(F_{s-1})\right)\right), & s \in \{2, 3, 4\} \\ \Phi_{1\times 1,\, s=1,\, p=0}^{(C_s)}\!\left(\text{MMBlock}_i(F_{s-1})\right), & s = 5 \end{cases}$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`MMBlock`, `LMFRNet.__init__`)
- **Kode Koresponden:**

```python
class MMBlock(nn.Sequential):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, act='relu'):
        super(MMBlock, self).__init__()
        for i in range(num_layers):
            layer = MMConv(
                num_input_features + i * growth_rate,
                growth_rate,
                bn_size,
                act=act,
            )
            self.add_module('mmLayer%d' % (i + 1), layer)
```

```python
# Di dalam LMFRNet.__init__:
def __init__(
    self,
    growth_rate=[24, 24, 24, 24],
    block_config=[3, 4, 8, 3],
    num_init_features=32,
    bottleneck_width=[1, 1, 1, 1],
    num_classes=10,
    act='relu',
):
    ...
    num_features = num_init_features  # 32
    for i, num_layers in enumerate(block_config):  # [3, 4, 8, 3] -> Stages 2, 3, 4, 5
        block = MMBlock(
            num_layers=num_layers,
            num_input_features=num_features,
            bn_size=bottleneck_widths[i],
            growth_rate=growth_rates[i],
            act=act,
        )
        self.features.add_module('MMCBlock%d' % (i + 1), block)
        num_features = num_features + num_layers * growth_rates[i]

        # Transisi Conv 1x1 (stride=1, padding=0)
        self.features.add_module(
            'tran_ConvNormRelu%d' % (i + 1),
            ConvNormAct(
                num_features,
                num_features,
                act=act,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
        )

        # AvgPool 2x2 (stride=2) hanya untuk Stages 2, 3, 4; dilewati pada Stage 5
        if i != len(block_config) - 1:
            self.features.add_module(
                'tran_pool%d' % (i + 1),
                nn.AvgPool2d(kernel_size=2, stride=2),
            )
```

### 2.5 Stage 6 — GAP & Classification Head (Sec. 2.2, Fig. 1b bawah, Table 1)

- **Pernyataan di Paper (Sec. 2.2, Hal. 5 & Sec. 4.4.2):** Stage 6 mengagregasi feature map akhir berukuran $464 \times 4 \times 4$ menggunakan Global Average Pooling menjadi vektor berdimensi $464$, lalu memproyeksikannya melalui FC layer ke jumlah kelas ($10$ untuk CIFAR-10, $100$ untuk CIFAR-100).
- **Representasi Matematika:**

  $$\mathbf{z} = \text{GAP}(F_5) \in \mathbb{R}^{B \times 464}, \qquad \mathbf{o} = \mathbf{z}\mathbf{W}^\top + \mathbf{b} \in \mathbb{R}^{B \times K}$$

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`LMFRNet.__init__`, `LMFRNet.forward`)
- **Kode Koresponden:**

```python
# Di LMFRNet.__init__:
self.classifier = nn.Linear(num_features, num_classes)  # Linear(464, 10) atau Linear(464, 100)
self.add_module('fc', self.classifier)

# Di LMFRNet.forward:
def forward(self, x):
    features = self.features(x)
    out = F.avg_pool2d(
        features,
        kernel_size=(features.size(2), features.size(3)),
    ).view(features.size(0), -1)
    out = self.classifier(out)
    return out
```

### 2.6 Inisialisasi Bobot (Implementasi Kode Baseline)

- **Pernyataan di Paper:** Tidak disebutkan secara eksplisit dalam teks paper, tetapi diterapkan secara deterministik saat instansiasi model pada kode baseline.
- **Representasi Matematika:**

  - Layer `Conv2d` (inisialisasi Kaiming/He normal untuk fan-out):

    $$W \sim \mathcal{N}\!\left(0,\, \sqrt{\frac{2}{k_h \cdot k_w \cdot C_{\text{out}}}}\right)$$

  - Layer `BatchNorm2d`: $\gamma = 1$, $\beta = 0$.
  - Layer `Linear`: $W \sim \mathcal{N}(0, 0.01)$, $b = 0$.

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (`LMFRNet._initialize_weights`)
- **Kode Koresponden:**

```python
def _initialize_weights(self):
    for m in self.modules():
        if isinstance(m, nn.Conv2d):
            n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            m.weight.data.normal_(0, math.sqrt(2. / n))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            m.weight.data.normal_(0, 0.01)
            m.bias.data.zero_()
```

### 2.7 Verifikasi Dimensi Tensor (Table 1 Paper vs. Kode)

Seluruh perubahan dimensi di [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) cocok 1-ke-1 dengan Table 1 pada paper:

| Stage (Paper) | Layer di Paper (Table 1) | Modul di [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) | Rumus Channel | Dimensi Output $(C \times H \times W)$ |
| :--- | :--- | :--- | :--- | :--- |
| Input | Color Image | Input tensor `x` | $C_0 = 3$ | $3 \times 32 \times 32$ |
| **Stage 1** | Conv $3\times 3$, stride 1 | `stemBlock` | $C_1 = 32$ | $32 \times 32 \times 32$ |
| **Stage 2** | MF Block $\times 3$ | `MMCBlock1` (`mmLayer1..3`) | $32 + 3 \times 24 = 104$ | $104 \times 32 \times 32$ |
| | Conv $1\times 1$, stride 1 | `tran_ConvNormRelu1` | $104$ | $104 \times 32 \times 32$ |
| | AvgPool $2\times 2$, stride 2 | `tran_pool1` | $104$ | $104 \times 16 \times 16$ |
| **Stage 3** | MF Block $\times 4$ | `MMCBlock2` (`mmLayer1..4`) | $104 + 4 \times 24 = 200$ | $200 \times 16 \times 16$ |
| | Conv $1\times 1$, stride 1 | `tran_ConvNormRelu2` | $200$ | $200 \times 16 \times 16$ |
| | AvgPool $2\times 2$, stride 2 | `tran_pool2` | $200$ | $200 \times 8 \times 8$ |
| **Stage 4** | MF Block $\times 8$ | `MMCBlock3` (`mmLayer1..8`) | $200 + 8 \times 24 = 392$ | $392 \times 8 \times 8$ |
| | Conv $1\times 1$, stride 1 | `tran_ConvNormRelu3` | $392$ | $392 \times 8 \times 8$ |
| | AvgPool $2\times 2$, stride 2 | `tran_pool3` | $392$ | $392 \times 4 \times 4$ |
| **Stage 5** | MF Block $\times 3$ | `MMCBlock4` (`mmLayer1..3`) | $392 + 3 \times 24 = 464$ | $464 \times 4 \times 4$ |
| | Conv $1\times 1$, stride 1 | `tran_ConvNormRelu4` | $464$ | $464 \times 4 \times 4$ |
| **Stage 6** | Global Average Pooling | `F.avg_pool2d(..., (4, 4)).view(...)` | $464$ | $464$ |
| | Fully Connected Layer | `self.classifier` (`nn.Linear`) | $10$ / $100$ | $10$ (CIFAR-10) / $100$ (CIFAR-100) |

## 3. Dataset & Augmentasi Data (Section 3 & Section 4.2.4)

### 3.1 Dataset (Section 3, Table 2, Section 4.4.2–4.4.4)

- **Pernyataan di Paper:**
  - **CIFAR-10 (Sec. 3 & Table 2):** $60{,}000$ citra warna $32 \times 32$ ($50{,}000$ training, $10{,}000$ testing) dalam $10$ kelas.
  - **CIFAR-100 (Sec. 4.4.2):** $100$ kelas dengan struktur dimensi sama; jumlah neuron output FC diubah menjadi $100$ sehingga jumlah parameter bertambah dari `0.52 M` menjadi `0.56 M`.
  - **MNIST (Sec. 4.4.3) & Fashion-MNIST (Sec. 4.4.4):** Validasi tambahan pada citra grayscale (MNIST dilatih 30 epoch, akurasi `99.71%`; Fashion-MNIST akurasi `94.11%`). *Tidak terdapat di kode baseline repositori.*
- **Representasi Matematika Perubahan Jumlah Parameter FC (CIFAR-10 ke CIFAR-100):**

  $$\Delta P = C_{\text{final}} \cdot (K_{100} - K_{10}) + (K_{100} - K_{10}) = 464 \times 90 + 90 = 41{,}850$$

  $$P_{\text{CIFAR-100}} = 520{,}802 + 41{,}850 = 562{,}652 \approx 0.56\,\text{M}$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`DATASET_CONFIG`, `build_dataloaders`)
- **Kode Koresponden:**

```python
# Konfigurasi dataset pada main.py:
# CIFAR-10  -> torchvision.datasets.CIFAR10, num_classes=10, cutout_length=16
# CIFAR-100 -> torchvision.datasets.CIFAR100, num_classes=100, cutout_length=8
# Instansiasi model:
net = LMFRNet(num_classes=num_classes)
```

### 3.2 Strategi Augmentasi `Crop` (Section 4.2.4)

- **Pernyataan di Paper (Sec. 4.2.4):** *Crop — randomly crop and pad images* untuk meningkatkan ketahanan terhadap translasi spasial.
- **Representasi Matematika:**

  Citra $X \in \mathbb{R}^{3 \times 32 \times 32}$ diberi zero-padding sebesar $p = 4$ di keempat sisi menjadi $X_{\text{pad}} \in \mathbb{R}^{3 \times 40 \times 40}$, lalu dipotong secara acak pada koordinat $(r_0, c_0) \sim \mathcal{U}\{0, \dots, 8\}^2$:

  $$X_{\text{crop}}[:, i, j] = X_{\text{pad}}[:, r_0 + i, c_0 + j], \quad i, j \in \{0, \dots, 31\}$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`build_dataloaders`)
- **Kode Koresponden:**

```python
transforms.RandomCrop(32, padding=4)
```

### 3.3 Strategi Augmentasi `HFlip` (Section 4.2.4)

- **Pernyataan di Paper (Sec. 4.2.4):** *HFlip — randomly flip images horizontally.*
- **Representasi Matematika:**

  Dengan probabilitas $p_{\text{flip}} = 0.5$:

  $$X_{\text{flip}}[:, i, j] = \begin{cases} X[:, i,\, W - 1 - j], & \text{dengan probabilitas } 0.5 \\ X[:, i, j], & \text{dengan probabilitas } 0.5 \end{cases}$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`build_dataloaders`)
- **Kode Koresponden:**

```python
transforms.RandomHorizontalFlip()
```

### 3.4 Strategi Augmentasi `Norm` (Section 4.2.4)

- **Pernyataan di Paper (Sec. 4.2.4):** *Norm — pixel values normalized to a standard distribution.*
- **Representasi Matematika:**

  Setelah skala piksel dikonversi dari $[0, 255]$ ke $[0, 1]$ oleh `ToTensor()`, setiap channel $c \in \{R, G, B\}$ dinormalisasi secara Z-score:

  $$X_{\text{norm}}[c, i, j] = \frac{X[c, i, j] - \mu_c}{\sigma_c}$$

  - **CIFAR-10:** $\boldsymbol{\mu} = (0.4914, 0.4822, 0.4465)$, $\boldsymbol{\sigma} = (0.2023, 0.1994, 0.2010)$.
  - **CIFAR-100:** $\boldsymbol{\mu} = (0.5071, 0.4867, 0.4408)$, $\boldsymbol{\sigma} = (0.2675, 0.2565, 0.2761)$.

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`build_dataloaders`) dan [LMFRNet/utils.py](https://www.google.com/search?q=LMFRNet%2Futils.py) (`get_mean_and_std`)
- **Kode Koresponden:**

```python
# Pada LMFRNet/main.py:
transforms.ToTensor(),
transforms.Normalize(mean, std),

# Helper komputasi statistik pada LMFRNet/utils.py:
def get_mean_and_std(dataset):
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    for inputs, targets in dataloader:
        for i in range(3):
            mean[i] += inputs[:, i, :, :].mean()
            std[i] += inputs[:, i, :, :].std()
    mean.div_(len(dataset))
    std.div_(len(dataset))
    return mean, std
```

### 3.5 Strategi Augmentasi `Cutout` (Section 4.2.4)

- **Pernyataan di Paper (Sec. 4.2.4):** *Cutout — randomly mask out a rectangular region in input images* untuk memaksa jaringan tidak bergantung pada satu fitur lokal saja.
- **Representasi Matematika:**

  Diberikan jumlah lubang $n_{\text{holes}} = 1$ dan panjang sisi $L$ ($L = 16$ untuk CIFAR-10, $L = 8$ untuk CIFAR-100). Pusat $(y, x)$ dipilih acak dari $\{0, \dots, H-1\} \times \{0, \dots, W-1\}$, dengan batas clipping:

  $$y_1 = \text{clip}\!\left(y - \left\lfloor \frac{L}{2} \right\rfloor,\, 0,\, H\right), \quad y_2 = \text{clip}\!\left(y + \left\lfloor \frac{L}{2} \right\rfloor,\, 0,\, H\right)$$

  $$x_1 = \text{clip}\!\left(x - \left\lfloor \frac{L}{2} \right\rfloor,\, 0,\, W\right), \quad x_2 = \text{clip}\!\left(x + \left\lfloor \frac{L}{2} \right\rfloor,\, 0,\, W\right)$$

  Mask biner $M \in \{0, 1\}^{H \times W}$ bernilai $0$ pada $[y_1, y_2) \times [x_1, x_2)$ dan $1$ di luarnya, lalu diterapkan secara element-wise (Hadamard product):

  $$X_{\text{cut}} = X_{\text{norm}} \odot M$$

- **Tautan File:** [LMFRNet/util/cutout.py](https://www.google.com/search?q=LMFRNet%2Futil%2Fcutout.py) (`Cutout`) dan [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`build_dataloaders`)
- **Kode Koresponden:**

```python
class Cutout(object):
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        h = img.size(1)
        w = img.size(2)
        mask = np.ones((h, w), np.float32)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask
        return img
```

### 3.6 Strategi Gabungan `All` vs. Data Uji (Section 4.2.4)

- **Pernyataan di Paper (Sec. 4.2.4):** Menggabungkan keempat strategi (*Crop + HFlip + Norm + Cutout*) menghasilkan akurasi tertinggi pada eksperimen. Data uji tidak dikenai augmentasi acak.
- **Representasi Matematika:**

  $$T_{\text{train}} = \text{Cutout} \circ \text{Norm} \circ \text{ToTensor} \circ \text{HFlip} \circ \text{Crop}$$

  $$T_{\text{test}} = \text{Norm} \circ \text{ToTensor}$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`build_dataloaders`)
- **Kode Koresponden:**

```python
# Pipeline training (strategi "All"):
train_ops = [
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
    Cutout(n_holes=1, length=cutout_length),
]
transform_train = transforms.Compose(train_ops)

# Pipeline testing (deterministik):
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
```

## 4. Lingkungan, Hyperparameter, Training, & Evaluasi (Section 4.1, 4.2, 4.4, & 5)

### 4.1 Lingkungan Eksekusi & Akselerasi GPU (Section 4.1)

- **Pernyataan di Paper (Sec. 4.1):** Eksperimen dijalankan menggunakan PyTorch (`2.0.0+cu118`), TorchVision (`0.15.1+cu118`), Python `3.8.10`, Linux `5.4.0-132-generic`, Intel Xeon Platinum 8255C (12 vCPU), dan GPU NVIDIA RTX 3080 (CUDA).
- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`get_device`, `main`)
- **Kode Koresponden:**

```python
device = get_device()
net = net.to(device)
if device == 'cuda':
    net = torch.nn.DataParallel(net)
    cudnn.benchmark = True
```

### 4.2 Epochs & Training Loop (Section 4.2.1)

- **Pernyataan di Paper (Sec. 4.2.1):** Satu epoch merepresentasikan satu full pass melalui seluruh training set; model dilatih hingga **200 epoch** (konvergensi stabil dicapai di kisaran epoch 175–200).
- **Representasi Matematika:**

  Dengan ukuran training set $N_{\text{train}} = 50{,}000$ dan batch size $B_{\text{train}} = 128$, jumlah iterasi pembaruan parameter per epoch adalah:

  $$M = \left\lceil \frac{50{,}000}{128} \right\rceil = 391 \text{ iterasi/epoch}, \qquad M_{\text{total}} = 200 \times 391 = 78{,}200 \text{ iterasi}$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`main`, `train_epoch`)
- **Kode Koresponden:**

```python
# Default CLI: --epochs 200, batch_size=128 (train), 100 (test)
for epoch in range(start_epoch, args.epochs):
    train_loss, train_top1 = train_epoch(epoch, net, trainloader, criterion, optimizer, device)
    test_loss, test_top1 = evaluate(epoch, net, testloader, criterion, device)
    scheduler.step()
```

### 4.3 Learning Rate & Cosine Annealing Scheduler (Section 4.2.2)

- **Pernyataan di Paper (Sec. 4.2.2):** Paper membandingkan learning rate awal $\eta_0 \in \{0.1, 0.01, 0.001, 0.0001\}$ dan memilih $\eta_0 = 0.1$ sebagai konfigurasi terbaik. Pada kode baseline, $\eta_0 = 0.1$ diturunkan secara halus menggunakan `CosineAnnealingLR` selama $T_{\max} = 200$ epoch.
- **Representasi Matematika:**

  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min}) \left(1 + \cos\!\left(\frac{t}{T_{\max}}\pi\right)\right)$$

  dengan $\eta_{\max} = 0.1$, $\eta_{\min} = 0$, $T_{\max} = 200$, dan $t \in \{0, 1, \dots, 199\}$.

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`main`)
- **Kode Koresponden:**

```python
# --lr default 0.1, --epochs default 200
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
```

### 4.4 Optimizer SGD (Section 4.2.3)

- **Pernyataan di Paper (Sec. 4.2.3):** Paper mengevaluasi SGD dan Adam, lalu menunjukkan bahwa SGD memberikan generalisasi lebih baik untuk LMFRNet. Kode baseline menggunakan SGD dengan momentum $\mu = 0.9$ dan weight decay $\lambda = 5 \times 10^{-4}$.
- **Representasi Matematika:**

  Pada langkah optimasi ke-$t$ untuk parameter $\theta_t$:

  $$g_t = \nabla_{\theta} \mathcal{L}(\theta_t) + \lambda \theta_t$$

  $$v_t = \mu v_{t-1} + g_t$$

  $$\theta_{t+1} = \theta_t - \eta_t v_t$$

  dengan $\mu = 0.9$ dan $\lambda = 5 \times 10^{-4}$.

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`main`)
- **Kode Koresponden:**

```python
optimizer = optim.SGD(
    net.parameters(),
    lr=args.lr,
    momentum=0.9,
    weight_decay=5e-4,
)
```

### 4.5 Loss Function (Section 4.2.1)

- **Pernyataan di Paper (Sec. 4.2.1):** Training bertujuan meminimalkan loss function klasifikasi multi-kelas pada setiap mini-batch.
- **Representasi Matematika:**

  Cross-Entropy Loss standar (`label_smoothing = 0.0` pada baseline) untuk mini-batch berukuran $B$ dengan logit $\mathbf{o}_n \in \mathbb{R}^K$ dan label benar $y_n \in \{0, \dots, K-1\}$:

  $$\mathcal{L}_{\text{CE}} = -\frac{1}{B} \sum_{n=1}^{B} \log \frac{\exp(o_{n, y_n})}{\sum_{k=0}^{K-1} \exp(o_{n, k})}$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`main`, `train_epoch`)
- **Kode Koresponden:**

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.0)  # baseline: label_smoothing=0.0
# Di dalam train_epoch:
optimizer.zero_grad()
outputs = net(inputs)
loss = criterion(outputs, targets)
loss.backward()
optimizer.step()
```

### 4.6 Profiling Parameter & FLOPs (Section 4.4.1–4.4.2, Table 3 & Table 4)

- **Pernyataan di Paper (Sec. 4.4.1–4.4.2):** Total parameter LMFRNet adalah **`0.52 M`** pada CIFAR-10 (Top-1 `94.60%`, Table 3) dan **`0.56 M`** pada CIFAR-100 (Top-1 `75.82%`, Table 4).
- **Representasi Matematika:**

  $$P_{\text{total}} = \sum_{\theta \in \Theta} |\theta|$$

  Hasil verifikasi pada kode baseline:
  - CIFAR-10 ($K = 10$): $P_{\text{total}} = 520{,}802$ parameter (`0.52 M`), `53.42 M` FLOPs.
  - CIFAR-100 ($K = 100$): $P_{\text{total}} = 562{,}652$ parameter (`0.56 M`), `53.46 M` FLOPs.

- **Tautan File:** [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) (blok `__main__`) dan [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`main`)
- **Kode Koresponden:**

```python
# Pada LMFRNet/OurLMFRNet.py:
from thop import profile
input_tensor = torch.randn(1, 3, 32, 32)
flops, params = profile(model, inputs=(input_tensor,))

# Pada LMFRNet/main.py:
total_params = sum(p.numel() for p in net.parameters())
```

### 4.7 Evaluasi Metrik Top-1 Accuracy & Penyimpanan Checkpoint (Section 4.4)

- **Pernyataan di Paper (Sec. 4.4):** Evaluasi kinerja klasifikasi pada test set diukur menggunakan metrik **Top-1 Accuracy (%)**.
- **Representasi Matematika:**

  $$\hat{y}_n = \arg\max_{k \in \{0, \dots, K-1\}} o_{n, k}, \qquad \text{Acc}_{\text{Top-1}} = \frac{100}{N_{\text{test}}} \sum_{n=1}^{N_{\text{test}}} \mathbb{I}(\hat{y}_n = y_n)$$

- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) (`evaluate`, `main`)
- **Kode Koresponden:**

```python
# Di dalam evaluate():
_, topk = outputs.topk(1, dim=1)
predicted = topk[:, 0]
correct_top1 += predicted.eq(targets).sum().item()
total += targets.size(0)
top1 = 100. * correct_top1 / total

# Penyimpanan checkpoint terbaik saat akurasi uji meningkat:
if test_top1 > best_acc:
    best_acc = test_top1
    torch.save(state, ckpt_path)
```

### 4.8 Entrypoint Program Utama (Section 5 & Dokumentasi)

- **Pernyataan di Paper (Sec. 5):** Kode sumber tersedia secara terbuka di `https://github.com/wgqhandsome/LMFRNet`, dengan `main.py` sebagai program utama untuk menjalankan training dan evaluasi.
- **Tautan File:** [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) dan [LMFRNet/README.md](https://www.google.com/search?q=LMFRNet%2FREADME.md)
- **Kode Koresponden:**

```python
if __name__ == '__main__':
    main()
```

## 5. Analisis Gap & Perbedaan (Paper vs. Kode Baseline)

### A. Ada di Paper, tetapi Tidak Ada di Kode Baseline

| Item di Paper | Lokasi di Paper | Status pada Kode Baseline |
| :--- | :--- | :--- |
| **Plain Block (Ablasi tanpa Concatenation)** | Sec. 4.3, Fig. 7b & Fig. 8 (`0.78 M` parameter, Top-1 `66.3%` vs. MF Block `94.6%`) | Tidak diimplementasikan di [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py). |
| **Optimizer Adam** | Sec. 4.2.3, Fig. 5 & Fig. 6b | [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) hanya mengimplementasikan `optim.SGD`, tanpa opsi `optim.Adam`. |
| **Dataset MNIST & Fashion-MNIST** | Sec. 3, Sec. 4.4.3 (`99.71%`, 30 epoch), Sec. 4.4.4 (`94.11%`, `0.520 M` parameter, Table 5) | Tidak ada dataloader MNIST/Fashion-MNIST di [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py), dan `StemBlock` di [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) meng-hardcode `3` channel input. |
| **Model Pembanding SOTA** | Tables 3, 4, 5 (SqueezeNet, ShuffleNet/V2, MobileNet/V2, GoogLeNet, DenseNet121, ResNet50, VGG13, dll.) | Tidak tersedia di repositori ini; komentar atribusi di [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) merujuk ke `kuangliu/pytorch-cifar`. |
| **Toggle Ablasi Augmentasi Individu** | Sec. 4.2.4 (*Baseline*, *Norm*, *HFlip*, *Crop*, *Cutout* terpisah) | Tidak ada flag CLI terpisah pada baseline [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py); langsung menggunakan strategi gabungan *All*. |

### B. Ada di Kode Baseline, tetapi Tidak Dijelaskan Eksplisit di Paper

| Detail pada Kode Baseline | Tautan File | Keterangan Perbedaan |
| :--- | :--- | :--- |
| **`CosineAnnealingLR`, `momentum=0.9`, `weight_decay=5e-4`, `batch_size=128/100`** | [LMFRNet/main.py](https://www.google.com/search?q=LMFRNet%2Fmain.py) | Aktif secara default di kode baseline, tetapi tidak dicantumkan secara eksplisit dalam teks paper. |
| **`ConvNormAct` pada Setiap Cabang MF Block & Transisi** | [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) | Fig. 1d paper hanya menuliskan `Conv, 1×1` dan `Conv, 3×3`, sedangkan di kode setiap konvolusi dibungkus `Conv2d(bias=False) -> BatchNorm2d -> ReLU`. |
| **Perbedaan `bias` pada `StemBlock` vs. `ConvNormAct`** | [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) | `StemBlock` memakai `bias=True` (default PyTorch), sedangkan `ConvNormAct` secara eksplisit memakai `bias=False`. |
| **Inisialisasi Bobot (`_initialize_weights`)** | [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) | Tidak dibahas di paper, tetapi kode menginisialisasi `Conv2d` dengan $\mathcal{N}(0, \sqrt{2 / (k_h k_w C_{\text{out}})})$, `BatchNorm2d` dengan $(1, 0)$, dan `Linear` dengan $\mathcal{N}(0, 0.01)$. |
| **Penamaan Kelas Modul** | [LMFRNet/OurLMFRNet.py](https://www.google.com/search?q=LMFRNet%2FOurLMFRNet.py) | Istilah **MF Block** (Multi-Feature Block) di paper dinamai `MMConv` (satu unit blok) dan `MMBlock` (tumpukan blok per stage) di kode sumber. |
