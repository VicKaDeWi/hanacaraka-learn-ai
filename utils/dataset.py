"""Fungsi bersama untuk membaca dataset aksara Jawa."""
import hashlib
import re
from pathlib import Path

import pandas as pd

SEED = 42
UKURAN = (224, 224)
EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp"}

# WAJIB diisi setelah melihat contoh nama file di 01_eda.
# Kurung (...) menandai ID gambar asli. Contoh untuk "ha_012_aug3.png": r"^[a-z]+_(\d+)_aug"
POLA_ID = r"^(?:[a-z]+_original_)?([a-z]+\d+\.[a-z0-9]+)"


def ambil_id(nama_file):
    if POLA_ID is None:
        raise ValueError("Isi dulu POLA_ID di utils/dataset.py")
    cocok = re.search(POLA_ID, nama_file)
    if cocok is None:
        # Sengaja error: file yang salah dikelompokkan bisa menyebabkan leakage
        raise ValueError(f"POLA_ID tidak cocok dengan file: {nama_file}")
    return cocok.group(1)


def daftar_file(folder_data):
    """Membaca folder_data/{train,test}/{kelas}/gambar menjadi DataFrame."""
    baris = []
    for asal in ("train", "test"):
        for p in sorted(Path(folder_data, asal).glob("*/*")):
            if p.suffix.lower() in EKSTENSI:
                baris.append({"path": p.relative_to(folder_data).as_posix(),
                              "kelas": p.parent.name, "asal": asal,
                              "md5": hashlib.md5(p.read_bytes()).hexdigest()})
    if not baris:
        raise FileNotFoundError(f"Tidak ada gambar di {folder_data}")
    return pd.DataFrame(baris)


def buat_dataset(df, folder_data, kelas, preprocess, latih=False, batch=32):
    """Membuat tf.data: baca, resize, augmentasi ringan (train saja), preprocess."""
    import tensorflow as tf

    def baca(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return tf.image.resize(img, UKURAN), label

    paths = [str(Path(folder_data, p)) for p in df["path"]]
    labels = [kelas.index(k) for k in df["kelas"]]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if latih:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(baca, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if latih:
        # Tanpa flip dan rotasi besar agar bentuk aksara tidak berubah
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomTranslation(0.05, 0.05, fill_mode="nearest", seed=SEED),
            tf.keras.layers.RandomZoom(0.05, fill_mode="nearest", seed=SEED),
            tf.keras.layers.RandomContrast(0.1, seed=SEED),
        ])
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0, 255), y))
    return ds.map(lambda x, y: (preprocess(x), y)).prefetch(tf.data.AUTOTUNE)


def siapkan_baja(folder_data):
    """Unduh BAJA, ambil aksara dasar, seragamkan gambar, kembalikan tabel split."""
    import kagglehub
    from PIL import Image
    from utils.preprocess import normalisasi

    sumber = Path(kagglehub.dataset_download("pratamas/baja-dataset"))
    csv = next(sumber.rglob("baja_split_v13.csv"))
    akar = next(sumber.rglob("baja_balanced")).parent
    df = pd.read_csv(csv)
    df = df[df["category"] == "aksara-dasar"].reset_index(drop=True)
    for p in df["path"]:
        tujuan = Path(folder_data, p).with_suffix(".png")
        if not tujuan.exists():
            tujuan.parent.mkdir(parents=True, exist_ok=True)
            normalisasi(Image.open(akar / p)).save(tujuan)
    df["asli"] = akar.as_posix() + "/" + df["path"]
    df["path"] = df["path"].map(lambda p: Path(p).with_suffix(".png").as_posix())
    return df.rename(columns={"character": "kelas", "group": "group_id"})
