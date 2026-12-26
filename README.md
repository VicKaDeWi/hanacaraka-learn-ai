# HanacarakaLearn AI
Handwritten Javanese Script Recognition for Interactive Learning
Using MobileNetV2 and ResNet50

## Deskripsi Proyek
Aplikasi web untuk membantu belajar aksara Jawa (20 aksara nglegena)
melalui pengenalan tulisan tangan.
(Tambahkan latar belakang dengan kalimatmu sendiri.)

## Dataset
- Sumber: https://www.kaggle.com/datasets/hannanhunafa/javanese-script-aksara-jawa-augmented
- 9.382 file (8.182 train, 1.200 test), sudah termasuk augmentasi
- Gambar asli: 299 ID di train, 42 ID di test

## Pembagian Data
Data dibagi berdasarkan ID gambar asli agar tidak bocor.
Validation: 3 gambar asli per kelas dari folder train.

## Keterbatasan Evaluasi
Test hanya berisi 2 gambar asli per kelas (3 untuk la dan ta),
sehingga akurasinya cenderung optimis.

## Model
[diisi setelah training]

## Hasil dan Analisis

| Model | Val Acc | Test A Acc | Test A Macro F1 | Ukuran (MiB) | Inferensi (ms) |
|---|---|---|---|---|---|
| MobileNetV2 | 85,3% | 93,9% | 0,940 | 10,6 | 161 |
| MobileNetV2 fine-tuned | 86,0% | 96,7% | 0,967 | 10,6 | 170 |
| ResNet50 | 90,9% | 95,1% | 0,952 | 92,8 | 263 |
| ResNet50 fine-tuned | 92,6% | 95,6% | 0,957 | 92,8 | 263 |
| Ensemble (fine-tuned) | 91,2% | 96,0% | 0,961 | 103,3 | 433 |

Waktu inferensi diukur per satu gambar di Google Colab.

- Model default dipilih dari validation, yaitu ResNet50 fine-tuned.
- Di Test A, MobileNetV2 fine-tuned justru tertinggi (96,7%). Test A hanya
  berasal dari 42 ID gambar asli, sehingga selisih kecil belum meyakinkan.
- Ensemble tidak melampaui model tunggal terbaik di validation.
- Kesalahan terbesar: la dan ta ditebak ha. Ketiganya berbentuk mirip
  (deretan lengkungan), dan pembedanya hanya detail kecil di bagian dalam.
- Kedua model overfitting (akurasi train sekitar 99%), kemungkinan karena
  variasi gambar asli sedikit.
- MobileNetV2 jauh lebih ringan, sedangkan ResNet50 lebih akurat di validation.

## Instalasi dan Cara Menjalankan
[diisi setelah aplikasi jadi]

## Demo
[diisi setelah deploy]