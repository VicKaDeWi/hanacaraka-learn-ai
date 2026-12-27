# HanacarakaLearn AI
Handwritten Javanese Script Recognition for Interactive Learning
Using MobileNetV2 and ResNet50

## Deskripsi Proyek
Aplikasi web untuk membantu belajar aksara Jawa (20 aksara nglegena)
melalui pengenalan tulisan tangan.
(Tambahkan latar belakang dengan kalimatmu sendiri.)

## Dataset
- Sumber: https://www.kaggle.com/datasets/pratamas/baja-dataset
- Dipakai: kategori aksara dasar, 20 kelas, 10.270 gambar (termasuk sebagian augmentasi)
- Split bawaan dataset: 9.432 train, 421 validation, 417 test
- Dataset tidak disertakan di repositori, notebook mengunduhnya otomatis

## Preprocessing
Hitam-putih, huruf dipotong dan diletakkan di tengah (224x224), goresan diambil
rangkanya lalu ditebalkan sama rata. Aplikasi memakai fungsi yang sama
(`utils/preprocess.py`). Augmentasi training: translasi, zoom, dan kontras ringan.

## Model
MobileNetV2 dan ResNet50 pretrained ImageNet. Tahap 1: backbone dibekukan,
head dilatih. Tahap 2: fine-tuning 30 layer terakhir (learning rate 1e-5).

## Hasil dan Analisis
| Model | Val Acc | Test Acc | Test Macro F1 | Ukuran (MiB) | Inferensi (ms) |
|---|---|---|---|---|---|
| MobileNetV2 | 90,0% | 90,4% | 0,902 | 10,6 | 282 |
| MobileNetV2 fine-tuned | 94,5% | 94,7% | 0,947 | 10,6 | 247 |
| ResNet50 | 86,5% | 86,1% | 0,853 | 92,8 | 594 |
| ResNet50 fine-tuned | 97,9% | 97,1% | 0,971 | 92,8 | 617 |
| Ensemble (fine-tuned) | 97,9% | 98,1% | 0,980 | 103,3 | 864 |

Waktu inferensi diukur per satu gambar di Google Colab.

- Model default: ResNet50 fine-tuned (validation tertinggi, setara ensemble,
  tetapi lebih ringan dan cepat daripada ensemble).
- Fine-tuning menaikkan validation ResNet50 sekitar 11 poin dan MobileNetV2 4,5 poin.
- Sebelum fine-tuning MobileNetV2 lebih unggul, sesudahnya ResNet50 yang unggul.
- MobileNetV2 sekitar 9 kali lebih kecil, cocok untuk perangkat terbatas.

## Keterbatasan
- Huruf berbeda dari penulis atau grup yang sama dapat muncul di train dan test,
  sehingga akurasi bisa lebih optimis dibanding pada penulis baru.
- Foto kertas berbeda dari data latih, sehingga bisa salah walaupun akurasi test tinggi.
- Model selalu memilih salah satu dari 20 kelas, termasuk untuk gambar yang bukan aksara.

## Instalasi dan Cara Menjalankan
Python 3.13.
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Demo
[ISI link Streamlit]
