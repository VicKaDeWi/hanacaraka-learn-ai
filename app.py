import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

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
    """Foto kertas -> tinta hitam, latar putih, dipotong lalu dibuat persegi."""
    abu = img.convert("L")
    abu.thumbnail((800, 800))
    latar = abu.filter(ImageFilter.GaussianBlur(25))   # perkiraan pencahayaan kertas
    tinta = (np.asarray(latar, float) - np.asarray(abu, float)) > 25
    if not tinta.any():
        return img
    ys, xs = np.where(tinta)
    potong = Image.fromarray(np.where(tinta, 0, 255).astype(np.uint8))
    potong = potong.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    sisi = int(max(potong.size) * 1.4)
    kanvas = Image.new("L", (sisi, sisi), 255)
    kanvas.paste(potong, ((sisi - potong.width) // 2, (sisi - potong.height) // 2))
    return kanvas.convert("RGB")


def prediksi(img, pilihan):
    """Preprocessing sama dengan training: RGB, resize 224, preprocess_input."""
    import tensorflow as tf
    kelas = json.loads((ROOT / "models" / "class_names.json").read_text())
    x = tf.image.resize(np.asarray(img, np.float32), (224, 224))[None]
    hasil = []
    for nama in MODEL[pilihan]:
        modul = "resnet50" if "resnet" in nama else "mobilenet_v2"
        prep = getattr(tf.keras.applications, modul).preprocess_input
        hasil.append(muat_model(nama)(prep(tf.identity(x)), training=False).numpy()[0])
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
    if st.checkbox("Bersihkan foto kertas", value=sumber == "Kamera", key=f"b{kunci}"):
        img = bersihkan(img)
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
    b.metric("Jumlah file dataset", "9.382")
    c.metric("Akurasi validation terbaik", "92,6%")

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
        if latin in ("ha", "la", "ta"):
            st.info("Catatan: ha, la, dan ta mirip sehingga model bisa tertukar.")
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
    st.write("Dataset: Javanese Script (Aksara Jawa) Augmented, Kaggle (hannanhunafa).")
    st.write("Teknologi: TensorFlow/Keras, MobileNetV2, ResNet50, Streamlit.")
