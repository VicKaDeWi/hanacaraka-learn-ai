import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

from utils.preprocess import normalisasi

from utils.normalisasi import normalisasi

ROOT = Path(__file__).parent
HASIL = ROOT / "results"
# latin: (aksara, contoh kata, arti)
AKSARA = {
    "ha": ("ꦲ", "hawa", "udara"), "na": ("ꦤ", "nanas", "nanas"), "ca": ("ꦕ", "cacing", "cacing"),
    "ra": ("ꦫ", "rambut", "rambut"), "ka": ("ꦏ", "kali", "sungai"), "da": ("ꦢ", "dalan", "jalan"),
    "ta": ("ꦠ", "tangan", "tangan"), "sa": ("ꦱ", "sapi", "sapi"), "wa": ("ꦮ", "watu", "batu"),
    "la": ("ꦭ", "lawang", "pintu"), "pa": ("ꦥ", "pari", "padi"), "dha": ("ꦝ", "dhuwit", "uang"),
    "ja": ("ꦗ", "jagung", "jagung"), "ya": ("ꦪ", "yuyu", "kepiting sungai"),
    "nya": ("ꦚ", "nyamuk", "nyamuk"), "ma": ("ꦩ", "manuk", "burung"), "ga": ("ꦒ", "gajah", "gajah"),
    "ba": ("ꦧ", "banyu", "air"), "tha": ("ꦛ", "thukul", "tumbuh"), "nga": ("ꦔ", "ngisor", "bawah"),
}
MODEL = {"ResNet50": ["resnet50_v2"], "MobileNetV2": ["mobilenetv2_v2"],
         "Ensemble": ["resnet50_v2", "mobilenetv2_v2"]}

st.set_page_config(page_title="HanacarakaLearn AI", page_icon="📜", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Javanese&display=swap');
.aksara {font-family:'Noto Sans Javanese',serif; font-size:3rem; line-height:2; text-align:center;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model...")
def muat_model(nama):
    import tensorflow as tf
    return tf.keras.models.load_model(ROOT / "models" / "deploy" / f"{nama}.keras", compile=False)


def bersihkan(img):
    """Ambil huruf di tengah foto saja -> tinta hitam, latar putih, persegi."""
    abu = img.convert("L")
    abu.thumbnail((800, 800))
    latar = abu.filter(ImageFilter.GaussianBlur(25))   # perkiraan pencahayaan kertas
    tinta = (np.asarray(latar, float) - np.asarray(abu, float)) > 25
    # Goresan yang berdekatan digabung menjadi satu kelompok
    label, n = ndimage.label(ndimage.binary_dilation(tinta, iterations=6))
    if n == 0:
        return img
    nomor = np.arange(1, n + 1)
    luas = ndimage.sum(tinta, label, nomor)
    pusat = np.array(ndimage.center_of_mass(tinta, label, nomor))
    jarak = np.linalg.norm(pusat / tinta.shape - 0.5, axis=1)
    # Bintik kecil diabaikan, lalu dipilih kelompok yang paling dekat ke tengah
    calon = np.where(luas >= max(50, 0.15 * luas.max()), jarak, np.inf)
    if not np.isfinite(calon).any():
        return img
    huruf = tinta & (label == nomor[calon.argmin()])
    ys, xs = np.where(huruf)
    potong = Image.fromarray(np.where(huruf, 0, 255).astype(np.uint8))
    potong = potong.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    sisi = int(max(potong.size) * 1.4)
    kanvas = Image.new("L", (sisi, sisi), 255)
    kanvas.paste(potong, ((sisi - potong.width) // 2, (sisi - potong.height) // 2))
    if sisi > 300:   # goresan tipis ditebalkan agar tidak hilang saat diperkecil
        kanvas = kanvas.filter(ImageFilter.MinFilter(3))
    return kanvas.convert("RGB")


def prediksi(img, pilihan):
    """Preprocessing sama dengan training: RGB, resize 224, preprocess_input."""
    import tensorflow as tf
    kelas = json.loads((ROOT / "models" / "class_names.json").read_text())
    x = tf.image.resize(np.asarray(img, np.float32), (224, 224))[None]
    hasil = []
    for nama in MODEL[pilihan]:
        # Versi v3 (latih ulang) dipakai otomatis jika filenya sudah ada
        baru = nama.replace("_v2", "_v3")
        masukan = x
        if (ROOT / "models" / "deploy" / f"{baru}.keras").exists():
            nama = baru
            masukan = tf.constant(normalisasi(img), tf.float32)[None]
        modul = "resnet50" if "resnet" in nama else "mobilenet_v2"
        prep = getattr(tf.keras.applications, modul).preprocess_input
        hasil.append(muat_model(nama)(prep(tf.identity(masukan)), training=False).numpy()[0])
    return pd.Series(np.mean(hasil, axis=0), index=kelas).sort_values(ascending=False)


def input_gambar(kunci):
    sumber = st.radio("Sumber gambar", ["Unggah", "Kamera"], horizontal=True, key=f"s{kunci}")
    if sumber == "Unggah":
        berkas = st.file_uploader("Gambar satu aksara", ["png", "jpg", "jpeg"], key=f"u{kunci}")
    else:
        berkas = st.camera_input("Foto satu aksara", key=f"k{kunci}")
    if berkas is None:
        return None
    img = ImageOps.exif_transpose(Image.open(berkas)).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    if st.checkbox("Bersihkan foto kertas", value=True, key=f"b{kunci}"):
        img = bersihkan(img)
    img = normalisasi(img).convert("RGB")   # sama dengan saat training
    st.image(img, caption="Gambar yang dibaca model", width=224)
    return img


def tampilkan_aksara(latin):
    st.markdown(f"<div class='aksara'>{AKSARA[latin][0]}</div>", unsafe_allow_html=True)


hal = st.sidebar.radio("Menu", ["Beranda", "Pengenalan Aksara", "Belajar", "Kuis",
                                "Analitik Model", "Tentang"])

if hal == "Beranda":
    st.title("HanacarakaLearn AI")
    st.write("Belajar aksara Jawa nglegena lewat pengenalan tulisan tangan.")
    a, b, c = st.columns(3)
    a.metric("Kelas aksara", 20)
    b.metric("Gambar aksara dasar", "10.270")
    akurasi = pd.read_csv(HASIL / "model_comparison.csv")["acc_val"].max()
    c.metric("Akurasi validation terbaik", f"{akurasi:.1%}")

elif hal == "Pengenalan Aksara":
    st.title("Pengenalan Aksara")
    pilihan = st.selectbox("Model", list(MODEL))
    img = input_gambar("kenal")
    if img is not None:
        p = prediksi(img, pilihan)
        latin, skor = p.index[0], p.iloc[0]
        tampilkan_aksara(latin)
        st.subheader(f"{latin} ({skor:.1%})")
        if skor < 0.7:
            st.warning("Model kurang yakin. Coba foto lebih jelas atau tulis lebih besar.")
        st.bar_chart(p.head(5))

elif hal == "Belajar":
    st.title("Belajar Aksara")
    kolom = st.columns(4)
    for i, (latin, (_, kata, arti)) in enumerate(AKSARA.items()):
        with kolom[i % 4].container(border=True):
            tampilkan_aksara(latin)
            contoh = ROOT / "assets" / "aksara_examples" / f"{latin}.png"
            if contoh.exists():
                st.image(str(contoh), caption="Contoh tulisan tangan", width=120)
            st.write(f"**{latin}** · {kata} ({arti})")

elif hal == "Kuis":
    st.title("Kuis Menulis")
    s = st.session_state
    s.setdefault("soal", random.choice(list(AKSARA)))
    s.setdefault("skor", 0)
    s.setdefault("total", 0)
    s.setdefault("no", 0)
    st.header(f"Tulis aksara: {s.soal}")
    st.caption(f"Skor: {s.skor} dari {s.total}")
    img = input_gambar(f"kuis{s.no}")
    if img is not None and st.button("Periksa", disabled=s.get("dijawab", False)):
        tebakan = prediksi(img, "ResNet50").index[0]
        s.total += 1
        s.skor += int(tebakan == s.soal)
        s.dijawab = True
        s.pesan = "Benar!" if tebakan == s.soal else f"Terbaca sebagai {tebakan}, coba lagi nanti."
    if s.get("dijawab"):
        st.info(s.pesan)
    if st.button("Soal berikutnya"):
        s.soal = random.choice([a for a in AKSARA if a != s.soal])
        s.no += 1
        s.dijawab = False
        st.rerun()

elif hal == "Analitik Model":
    st.title("Analitik Model")
    st.dataframe(pd.read_csv(HASIL / "model_comparison.csv"), hide_index=True)
    nama = st.selectbox("Model", ["resnet50_v2", "mobilenetv2_v2", "resnet50",
                                  "mobilenetv2", "ensemble"])
    st.image(str(HASIL / f"{nama}_confusion_matrix.png"))
    kurva = HASIL / f"{nama.removesuffix('_v2')}_accuracy_loss.png"
    if kurva.exists():
        st.caption("Kurva training tahap feature extraction")
        st.image(str(kurva))
    st.subheader("Laporan per kelas (Test A)")
    st.dataframe(pd.read_csv(HASIL / f"{nama}_test_a_classification_report.csv", index_col=0))

else:
    st.title("Tentang")
    st.write("UAP Pembelajaran Mesin, Universitas Muhammadiyah Malang.")
    st.write("Dataset: BAJA (aksara dasar), Kaggle (pratamas).")
    st.write("Teknologi: TensorFlow/Keras, MobileNetV2, ResNet50, Streamlit.")
