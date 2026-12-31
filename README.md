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

## 🌿 Sugeng Rawuh (Latar Belakang)

Aksara Jawa adalah bagian dari warisan budaya, tetapi latihan menulisnya sering tidak disertai umpan balik
langsung. HanacarakaLearn AI mencoba mengisi celah itu: pengguna menulis satu aksara di kertas, memfotonya,
lalu model menebak aksara yang ditulis.

**Tujuan:**
- Mengenali 20 aksara nglegena dari tulisan tangan.
- Menyediakan media belajar dan kuis yang mudah dipakai.
- Membandingkan model ringan (MobileNetV2) dengan model yang lebih dalam (ResNet50).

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

## 📜 Dataset

| Keterangan | Isi |
|---|---|
| Sumber | [BAJA Dataset (Kaggle, pratamas)](https://www.kaggle.com/datasets/pratamas/baja-dataset) |
| Bagian yang dipakai | Aksara dasar (20 kelas) |
| Jumlah | 10.270 gambar, termasuk sebagian hasil augmentasi |
| Pembagian (bawaan dataset) | 9.432 train, 421 validation, 417 test |

Dataset tidak disimpan di repositori. Notebook mengunduhnya otomatis.

## 🖌️ Alur Pengolahan

```mermaid
flowchart LR
    A[Gambar] --> B[Hitam-putih] --> C[Potong dan letakkan di tengah]
    C --> D[Seragamkan tebal goresan] --> E[224 x 224] --> F[Model]
```

Data latih dan foto pengguna melewati fungsi yang sama (`utils/preprocess.py`).
Augmentasi tambahan saat training: translasi, zoom, dan kontras ringan, tanpa flip.

## 🧠 Dua Model

| | MobileNetV2 | ResNet50 |
|---|---|---|
| Ide utama | Depthwise separable convolution, inverted residual | Residual connection |
| Parameter | 2,6 juta | 24,1 juta |
| Ukuran file | 10,6 MiB | 92,8 MiB |

Keduanya memakai *transfer learning* dari ImageNet dalam dua tahap: melatih bagian klasifikasi dengan
backbone beku (Adam, learning rate 1e-3), lalu *fine-tuning* 30 layer terakhir (learning rate 1e-5).

## 🏆 Hasil

| Model | Val Acc | Test Acc | Precision | Recall | F1 | Inferensi (ms) |
|---|---|---|---|---|---|---|
| MobileNetV2 | 90,0% | 90,4% | 91,0% | 90,4% | 90,2% | 282 |
| MobileNetV2 fine-tuned | 94,5% | 94,7% | 95,0% | 94,7% | 94,7% | 247 |
| ResNet50 | 86,5% | 86,1% | 88,1% | 85,5% | 85,3% | 594 |
| **ResNet50 fine-tuned** | **97,9%** | 97,1% | 97,3% | 97,1% | 97,1% | 617 |
| Ensemble (fine-tuned) | 97,9% | **98,1%** | 98,1% | 98,0% | 98,0% | 864 |

Precision, recall, dan F1 adalah rata-rata macro pada data test. Waktu inferensi diukur per gambar di Google Colab.

<details>
<summary>📈 Kurva training dan confusion matrix</summary>

**MobileNetV2**

![Kurva MobileNetV2](results/mobilenetv2_accuracy_loss.png)
![Confusion matrix MobileNetV2](results/mobilenetv2_v2_confusion_matrix.png)

**ResNet50**

![Kurva ResNet50](results/resnet50_accuracy_loss.png)
![Confusion matrix ResNet50](results/resnet50_v2_confusion_matrix.png)

Kurva menunjukkan tahap pertama (backbone beku).
</details>

## 🔍 Analisis

- **Fine-tuning paling berpengaruh**: validation ResNet50 naik sekitar 11 poin, MobileNetV2 sekitar 4,5 poin.
- **Akurasi lawan efisiensi**: ResNet50 lebih akurat di data test, MobileNetV2 sekitar 9 kali lebih kecil.
- **Ensemble** memberi akurasi test tertinggi, tetapi paling lambat.
- **Uji tulisan sendiri** (informal, satu penulis): MobileNetV2 terasa lebih sering benar daripada ResNet50.
  Ini belum diukur secara sistematis, sehingga belum bisa disimpulkan.

## ⚠️ Keterbatasan

- Huruf berbeda dari penulis atau grup yang sama dapat muncul di train dan test.
- Akurasi test tidak menjamin hasil pada foto kamera, terutama jika goresan tipis atau pencahayaan buruk.
- Hanya 20 aksara dasar, belum mencakup sandhangan dan pasangan.
- Model selalu memilih salah satu kelas, walaupun gambarnya bukan aksara.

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
