<div align="center">

# ꦲꦤꦕꦫꦏ
# HanacarakaLearn AI

**Handwritten Javanese Script Recognition for Interactive Learning Using MobileNetV2 and ResNet50**

*Sinau aksara Jawa lewat tulisan tanganmu.*

[![Demo](https://img.shields.io/badge/Demo-Buka_Aplikasi-8A5A30?style=for-the-badge&logo=streamlit&logoColor=white)](https://hanacaraka-learn-aigit-9fy8vs7nxhxjnt5fkmxcby.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.13-5C3319?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-C8952E?style=for-the-badge&logo=tensorflow&logoColor=white)

</div>

---

## 📋 Daftar Isi
[Konteks Akademik](#-academic-context) · [Latar Belakang](#-sugeng-rawuh-latar-belakang) · [Dataset](#-dataset) · [Preprocessing](#-data-preprocessing) · [Arsitektur](#-models-architecture) · [Performa](#-performance-comparison) · [Error Analysis](#-error-analysis) · [Fitur](#-fitur-aplikasi) · [Instalasi](#-menjalankan-secara-lokal)

## 🎓 Academic Context

- **Developer:** Vicka Dewi Anggraini
- **Student ID (NIM):** 202510370110065
- **Course:** Machine Learning
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Education
- **Data Type:** Image

## 🌿 Sugeng Rawuh (Latar Belakang)

Aksara Jawa adalah bagian dari warisan budaya, tetapi latihan menulisnya sering tidak disertai umpan balik
langsung. HanacarakaLearn AI mencoba mengisi celah itu: pengguna menulis satu aksara di kertas, memfotonya,
lalu model menebak aksara yang ditulis.

**Tujuan:**
- Mengenali 20 aksara nglegena dari tulisan tangan.
- Menyediakan media belajar dan kuis yang mudah dipakai.
- Membandingkan model ringan (MobileNetV2) dengan model yang lebih dalam (ResNet50).

## 📜 Dataset

| Keterangan | Isi |
|---|---|
| Sumber | [BAJA Dataset (Kaggle, pratamas)](https://www.kaggle.com/datasets/pratamas/baja-dataset) |
| Bagian yang dipakai | Aksara dasar |
| Jumlah kelas | 20 |
| Jumlah gambar | 10270 (termasuk sebagian hasil augmentasi) |
| Ukuran input model | 224 × 224 × 3 |

Dataset tidak disimpan di repositori. Notebook mengunduhnya otomatis.

### Data Distribution Visualization

```
Train      █████████████████████████████████████   9432  (91.8%)
Validation ██                                       421  (4.1%)
Test       ██                                       417  (4.1%)
```

<details>
<summary>Jumlah gambar per kelas</summary>

| Aksara | Train | Validation | Test | Total |
|---|---|---|---|---|
| ha | 455 | 22 | 20 | 497 |
| na | 514 | 18 | 18 | 550 |
| ca | 487 | 20 | 24 | 531 |
| ra | 464 | 28 | 20 | 512 |
| ka | 484 | 20 | 20 | 524 |
| da | 495 | 20 | 20 | 535 |
| ta | 479 | 20 | 20 | 519 |
| sa | 501 | 23 | 23 | 547 |
| wa | 453 | 23 | 23 | 499 |
| la | 492 | 20 | 20 | 532 |
| pa | 477 | 21 | 21 | 519 |
| dha | 461 | 22 | 22 | 505 |
| ja | 475 | 20 | 20 | 515 |
| ya | 469 | 21 | 21 | 511 |
| nya | 429 | 20 | 20 | 469 |
| ma | 495 | 18 | 18 | 531 |
| ga | 450 | 21 | 21 | 492 |
| ba | 461 | 20 | 20 | 501 |
| tha | 410 | 24 | 25 | 459 |
| nga | 481 | 20 | 21 | 522 |
</details>

## ⚙️ Data Preprocessing

```mermaid
flowchart TD
    A[BAJA: aksara dasar] --> B[Split bawaan: train, validation, test]
    B --> C[Latar putih, hitam-putih]
    C --> D[Potong huruf, letakkan di tengah]
    D --> E[Ambil rangka, seragamkan tebal goresan]
    E --> F[224 x 224 RGB]
    F --> G[preprocess_input sesuai arsitektur]
```

### Preprocessing Configuration

| Pengaturan | MobileNetV2 | ResNet50 |
|---|---|---|
| Normalisasi piksel | Skala ke [-1, 1] | RGB ke BGR, dikurangi rata-rata ImageNet |
| Augmentasi (train saja) | Translasi 5%, zoom 5%, kontras 10% | Sama |
| Flip | Tidak dipakai | Tidak dipakai |
| Batch size | 32 | 32 |
| Seed | 42 | 42 |

Flip tidak dipakai karena bentuk aksara akan berubah. Fungsi penyeragaman yang sama
([`utils/preprocess.py`](utils/preprocess.py)) dipakai saat training dan di aplikasi.

## 🏗️ Models Architecture

Kedua model memakai susunan bagian klasifikasi yang sama, sehingga yang berbeda hanya backbone-nya.

```
Input 224 × 224 × 3
  → Backbone pretrained ImageNet (MobileNetV2 atau ResNet50)
  → GlobalAveragePooling2D
  → Dense 256 (ReLU) → BatchNorm → Dropout 0.4
  → Dense 128 (ReLU) → Dropout 0.3
  → Dense 20 (Softmax)
```

| | MobileNetV2 | ResNet50 |
|---|---|---|
| Ide utama | Depthwise separable convolution, inverted residual | Residual (skip) connection |
| Kelebihan | Kecil dan cepat | Mampu belajar fitur yang lebih dalam |

| Konfigurasi training | Tahap 1: feature extraction | Tahap 2: fine-tuning |
|---|---|---|
| Layer yang dilatih | Bagian klasifikasi | Ditambah 30 layer terakhir backbone |
| Optimizer | Adam 1e-3 | Adam 1e-5 |
| Epoch maksimal | 15 | 10 |
| EarlyStopping | patience 3 | patience 3 |

Loss: sparse categorical crossentropy. BatchNorm pada backbone tetap dibekukan.

## 📊 Performance Comparison

| Model | Val Acc | Test Acc | Precision | Recall | F1 |
|---|---|---|---|---|---|
| MobileNetV2 | 90,0% | 90,4% | 91,0% | 90,4% | 90,2% |
| MobileNetV2 fine-tuned | 94,5% | 94,7% | 95,0% | 94,7% | 94,7% |
| ResNet50 | 86,5% | 86,1% | 88,0% | 85,5% | 85,3% |
| ResNet50 fine-tuned | 97,9% | 97,1% | 97,3% | 97,0% | 97,1% |
| Ensemble (fine-tuned) | 97,9% | 98,1% | 98,1% | 98,0% | 98,0% |

Precision, recall, dan F1 adalah rata-rata macro pada 417 gambar test.

### Performance Visualization

![Perbandingan akurasi](results/model_performance_comparison.png)

### Computational Efficiency

| Model | Parameter | Ukuran (MiB) | Inferensi (ms) |
|---|---|---|---|
| MobileNetV2 | 2.6 juta | 10.6 | 282 |
| MobileNetV2 fine-tuned | 2.6 juta | 10.6 | 247 |
| ResNet50 | 24.1 juta | 92.8 | 594 |
| ResNet50 fine-tuned | 24.1 juta | 92.8 | 617 |
| Ensemble (fine-tuned) | 26.8 juta | 103.3 | 864 |

![Perbandingan efisiensi](results/model_efficiency_comparison.png)

| Model | Training tahap 1 (menit) | Fine-tuning (menit) |
|---|---|---|
| MobileNetV2 | 24.6 | 12.3 |
| ResNet50 | 16.9 | 19.4 |

Diukur di Google Colab. Waktu bisa berbeda pada perangkat lain.

### Accuracy and Loss Visualization

Kurva berikut adalah tahap 1 (backbone dibekukan).

**MobileNetV2**

![Kurva MobileNetV2](results/mobilenetv2_accuracy_loss.png)

**ResNet50**

![Kurva ResNet50](results/resnet50_accuracy_loss.png)

## 🎯 Detailed Per-Class Performance

<details>
<summary>Precision, recall, dan F1 tiap aksara (model fine-tuned)</summary>

| Aksara | MobileNetV2 P | R | F1 | ResNet50 P | R | F1 | Jumlah test |
|---|---|---|---|---|---|---|---|
| ha | 0.94 | 0.85 | 0.89 | 0.95 | 1.00 | 0.98 | 20 |
| na | 0.94 | 0.94 | 0.94 | 0.90 | 1.00 | 0.95 | 18 |
| ca | 0.96 | 0.96 | 0.96 | 0.96 | 1.00 | 0.98 | 24 |
| ra | 0.95 | 0.90 | 0.92 | 0.95 | 0.95 | 0.95 | 20 |
| ka | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 20 |
| da | 0.88 | 0.75 | 0.81 | 1.00 | 0.95 | 0.97 | 20 |
| ta | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.97 | 20 |
| sa | 0.80 | 0.87 | 0.83 | 1.00 | 0.96 | 0.98 | 23 |
| wa | 1.00 | 0.91 | 0.95 | 0.92 | 1.00 | 0.96 | 23 |
| la | 0.90 | 0.90 | 0.90 | 1.00 | 0.95 | 0.97 | 20 |
| pa | 0.81 | 1.00 | 0.89 | 1.00 | 0.95 | 0.98 | 21 |
| dha | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.98 | 22 |
| ja | 0.95 | 0.90 | 0.92 | 1.00 | 0.95 | 0.97 | 20 |
| ya | 0.95 | 1.00 | 0.98 | 0.91 | 1.00 | 0.95 | 21 |
| nya | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 20 |
| ma | 1.00 | 0.94 | 0.97 | 1.00 | 0.94 | 0.97 | 18 |
| ga | 0.95 | 1.00 | 0.98 | 0.95 | 1.00 | 0.98 | 21 |
| ba | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 | 0.95 | 20 |
| tha | 1.00 | 1.00 | 1.00 | 0.96 | 1.00 | 0.98 | 25 |
| nga | 0.95 | 1.00 | 0.98 | 0.95 | 0.95 | 0.95 | 21 |
</details>

Aksara dengan recall terendah:
- MobileNetV2: `da` (recall 0.75), `ha` (recall 0.85), `sa` (recall 0.87)
- ResNet50: `ba` (recall 0.90), `ma` (recall 0.94), `ta` (recall 0.95)

## 🔍 Error Analysis

| Model | Benar | Salah |
|---|---|---|
| MobileNetV2 | 377 | 40 |
| MobileNetV2 fine-tuned | 395 | 22 |
| ResNet50 | 359 | 58 |
| ResNet50 fine-tuned | 405 | 12 |
| Ensemble (fine-tuned) | 409 | 8 |

- **Fine-tuning** mengurangi kesalahan kedua model, paling besar pada ResNet50.
- **ResNet50 sebelum fine-tuning** berada di bawah MobileNetV2, sesudahnya berbalik unggul.
- **Ensemble** paling sedikit salah, tetapi ukurannya gabungan dua model dan paling lambat.
- **Model default** dipilih dari validation: ResNet50 fine-tuned (setara ensemble, lebih ringan).

![Contoh salah prediksi](results/contoh_salah.png)

<details>
<summary>Confusion matrix semua model (baris: label asli, kolom: prediksi)</summary>

**MobileNetV2**

![Confusion matrix MobileNetV2](results/mobilenetv2_confusion_matrix.png)

**MobileNetV2 fine-tuned**

![Confusion matrix MobileNetV2 fine-tuned](results/mobilenetv2_v2_confusion_matrix.png)

**ResNet50**

![Confusion matrix ResNet50](results/resnet50_confusion_matrix.png)

**ResNet50 fine-tuned**

![Confusion matrix ResNet50 fine-tuned](results/resnet50_v2_confusion_matrix.png)

**Ensemble (fine-tuned)**

![Confusion matrix Ensemble (fine-tuned)](results/ensemble_confusion_matrix.png)

</details>

## ⚠️ Keterbatasan

- Huruf berbeda dari penulis atau grup yang sama dapat muncul di train dan test.
- Akurasi test tidak menjamin hasil pada foto kamera, terutama jika goresan tipis atau pencahayaan buruk.
- Hanya 20 aksara dasar, belum mencakup sandhangan dan pasangan.
- Model selalu memilih salah satu kelas, walaupun gambarnya bukan aksara.

## 🏮 Fitur Aplikasi

| Menu | Kegunaan |
|---|---|
| 🏠 Beranda | Ringkasan proyek, akurasi model, dan aksara hari ini |
| ✍️ Pengenalan Aksara | Unggah atau foto tulisan, pilih MobileNetV2, ResNet50, atau Ensemble |
| 📖 Belajar | 20 aksara disusun per baris *ha-na-ca-ra-ka*, dengan contoh kata |
| 🎯 Kuis | Tulis aksara yang diminta, model memeriksa jawabanmu |
| 📊 Analitik Model | Tabel metrik, confusion matrix, dan kurva training |
| ℹ️ Tentang | Informasi proyek dan pembuat |

**Ciri khas:** tampilan bernuansa sogan batik dengan motif kawung, sapaan bahasa Jawa, dan pembersihan
otomatis untuk foto kertas (mengambil huruf di tengah dan membuang bayangan atau bintik).

## 🚀 Menjalankan Secara Lokal

```bash
git clone https://github.com/VicKaDeWi/hanacaraka-learn-ai.git
cd hanacaraka-learn-ai
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Untuk melatih ulang, jalankan notebook `01` sampai `06` secara berurutan di Google Colab (GPU).

## 🗂️ Struktur Proyek

```
hanacaraka-learn-ai/
├── app.py                 # aplikasi Streamlit
├── utils/                 # dataset, preprocessing, tema, gambar contoh
├── notebooks/             # EDA, preprocessing, training, tuning, evaluasi
├── models/                # nama kelas dan model untuk web
├── results/               # metrik, grafik, confusion matrix
├── assets/                # contoh aksara
└── requirements.txt
```

## 🌱 Rencana Pengembangan

- Kanvas untuk menulis langsung di web.
- Menambah sandhangan dan pasangan.
- Pengujian dengan lebih banyak penulis.

## 👩‍💻 Pembuat

**Vicka Dewi Anggraini** · NIM 202510370110065
Informatika, Universitas Muhammadiyah Malang · Mata kuliah Pembelajaran Mesin (UAP)

<div align="center">

*Matur nuwun* 🙏

</div>
