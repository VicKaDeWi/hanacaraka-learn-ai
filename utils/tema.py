"""Tampilan bernuansa Jawa: warna sogan batik, motif kawung, dan aksara Jawa."""
import base64
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

# Motif kawung: empat bulatan lonjong mengelilingi satu titik
_SVG = ("<svg xmlns='http://www.w3.org/2000/svg' width='56' height='56'>"
        "<g fill='none' stroke='#C8952E' stroke-opacity='.28' stroke-width='1.5'>"
        "<ellipse cx='28' cy='13' rx='9' ry='13'/><ellipse cx='28' cy='43' rx='9' ry='13'/>"
        "<ellipse cx='13' cy='28' rx='13' ry='9'/><ellipse cx='43' cy='28' rx='13' ry='9'/>"
        "</g><circle cx='28' cy='28' r='2.5' fill='#C8952E' fill-opacity='.45'/></svg>")
KAWUNG = "url(data:image/svg+xml;base64," + base64.b64encode(_SVG.encode()).decode() + ")"

_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Marcellus&family=Noto+Sans+Javanese:wght@400;700&display=swap');
.stApp {background:#F3E6C8; color:#3B1F12;}
header[data-testid="stHeader"] {background:transparent;}
h1, h2, h3 {font-family:'Marcellus', Georgia, serif !important; color:#3B1F12 !important;}
h1 {border-bottom:4px double #C8952E; padding-bottom:.4rem;}
[data-testid="stSidebar"] {background-color:#3B1F12; background-image:KAWUNG; border-right:5px solid #C8952E;}
[data-testid="stSidebar"] * {color:#F8EFD8;}
.stButton button {background:#7A3E1D; color:#FFF6DF; border:2px solid #C8952E; border-radius:999px;}
.stButton button:hover {background:#1F3158; color:#FFF6DF; border-color:#C8952E;}
[data-testid="stMetric"] {background:#FFF8E8; border-top:4px solid #7A3E1D; padding:1rem;}
.aksara {font-family:'Noto Sans Javanese', serif; font-size:3rem; line-height:2; text-align:center; color:#3B1F12;}
.hero {background-color:#1F3158; background-image:KAWUNG; border:3px solid #C8952E;
       outline:8px solid #3B1F12; margin:8px 8px 2rem; padding:2.5rem 1rem; text-align:center;}
.hero .jawa {font-family:'Noto Sans Javanese', serif; font-size:clamp(2.2rem, 7vw, 4.5rem); color:#E8BC55; line-height:2;}
.hero .judul {font-family:'Marcellus', Georgia, serif; font-size:clamp(1.6rem, 4vw, 2.6rem); color:#FFF6DF;}
.hero p {color:#F3E6C8; margin:.5rem 0 0;}
.kartu {background:#FFF8E8; border:2px solid #C8952E; border-radius:90px 90px 8px 8px;
        text-align:center; padding:.8rem .5rem 1rem; margin-bottom:1rem;}
.kartu img {width:80%; max-width:120px; border-radius:6px;}
.kartu b {display:block; font-family:'Marcellus', Georgia, serif; font-size:1.3rem; color:#7A3E1D;}
.kartu span {font-size:.85rem; color:#3B1F12;}
.block-container {max-width:1250px; padding-top:2.5rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:.55rem .9rem; border-radius:14px; margin-bottom:.2rem;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {display:none;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#FFF3D6;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {color:#3B1F12;}
.papan {background:#8A5A30; border:3px solid #C8952E; border-radius:16px; text-align:center; padding:.8rem;}
.papan i {display:block; font-style:normal; font-family:'Noto Sans Javanese',serif; font-size:2rem;}
.papan b {display:block; font-family:'Marcellus',serif; font-size:1.25rem;} .papan span {font-size:.8rem;}
.tips {background:#5C3319; border:1px solid #C8952E; border-radius:16px; padding:1rem; margin-top:1rem; font-size:.9rem;}
.tips b {display:block; margin-bottom:.3rem;}
.spanduk {min-height:250px; border-radius:22px; background-size:cover; background-position:center bottom; padding:1.2rem; margin-bottom:1rem;}
.spanduk div {display:inline-block; background:rgba(255,248,232,.9); border-radius:18px; padding:.6rem 1.4rem;}
.spanduk span, .spanduk b {display:block;} .spanduk b {font-family:'Marcellus',serif; font-size:2.1rem;}
.spanduk .jawa {font-family:'Noto Sans Javanese',serif; font-size:1.5rem; color:#7A3E1D; line-height:2;}
.grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:1rem;}
.grid section {background:#FFF8E8; border:1px solid #DEC38F; border-radius:20px; padding:1rem 1.2rem;}
.grid h4 {font-family:'Marcellus',serif; color:#3B1F12; padding:0 0 .6rem;}
.grid p {display:flex; justify-content:space-between; margin:.5rem 0 .2rem;} .grid em {font-style:normal; font-weight:700;}
.grid p.tengah {display:block; text-align:center;} .grid .tengah h4 {text-align:left;}
.bar {background:#EAD9B4; border-radius:9px; height:9px;} .bar i {display:block; height:9px; border-radius:9px; background:#8A5A30;}
.grid .lebar {grid-column:span 2;}
.ubin {display:grid; grid-template-columns:repeat(5,1fr); gap:.6rem;}
.ubin figure {margin:0; background:#fff; border-radius:14px; text-align:center; padding:.3rem;} .ubin img {width:100%;}
@media (max-width:900px) {.grid {grid-template-columns:1fr;} .grid .lebar {grid-column:auto;}}
</style>"""


def pasang_tema():
    st.markdown(_CSS.replace("KAWUNG", KAWUNG), unsafe_allow_html=True)


# Pemandangan asli: gunung, candi bertingkat, dan pepohonan
_LANSKAP = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 260' preserveAspectRatio='xMidYMax slice'>"
    "<rect width='1200' height='260' fill='#EBCB93'/><circle cx='930' cy='75' r='42' fill='#FFF1C9'/>"
    "<path d='M0 190L230 55L300 95L360 70L600 200Z' fill='#B98A5E'/>"
    "<path d='M520 200L820 90L1010 175L1100 135L1200 180V220H520Z' fill='#A87548'/>"
    "<path d='M0 190Q300 150 600 200T1200 185V260H0Z' fill='#7A4A28'/>"
    "<path fill='#3B1F12' d='M840 215V190H862V168H884V146H902V128H914V108L925 90L936 108V128H948V146H966V168H988V190H1010V215Z'/>"
    "<path d='M0 225Q350 195 700 232T1200 222V260H0Z' fill='#4E2A16'/>"
    "<g fill='#3B1F12'><path d='M70 235l22-75 22 75zM120 240l18-58 18 58zM1110 232l24-82 24 82z'/></g></svg>")


def _uri(data, jenis):
    return f"data:image/{jenis};base64," + base64.b64encode(data).decode()


def spanduk():
    """Memakai assets/banner.jpg bila ada, selain itu ilustrasi lanskap."""
    foto = Path(__file__).parent.parent / "assets" / "banner.jpg"
    gambar = _uri(foto.read_bytes(), "jpeg") if foto.exists() else _uri(_LANSKAP.encode(), "svg+xml")
    st.markdown(f"<div class='spanduk' style='background-image:url({gambar})'><div>"
                "<span class='jawa'>ꦲꦤꦕꦫꦏ</span><b>Sugeng rawuh!</b>"
                "<span>Ayo sinau aksara Jawa lewat tulisan tanganmu.</span></div></div>",
                unsafe_allow_html=True)


def papan_nama():
    st.sidebar.markdown("<div class='papan'><i>ꦲ</i><b>HanacarakaLearn</b><span>Sinau aksara Jawa</span></div>",
                        unsafe_allow_html=True)


def tips():
    st.sidebar.markdown("<div class='tips'><b>Tips hari ini</b>Tulis satu aksara besar-besar dengan "
                        "spidol hitam di kertas putih polos.</div>", unsafe_allow_html=True)


def beranda(hasil, contoh, aksara):
    """Grid kartu di halaman Beranda, angkanya dibaca dari hasil evaluasi."""
    t = pd.read_csv(hasil / "model_comparison.csv").set_index("model")
    nama = {"mobilenetv2_v2": "MobileNetV2", "resnet50_v2": "ResNet50", "ensemble": "Ensemble"}
    batang = "".join(f"<p>{n}<em>{t.acc_test_a[k]:.1%}</em></p><div class='bar'><i style='width:{t.acc_test_a[k]:.1%}'></i></div>"
                     for k, n in nama.items())
    ubin = ""
    for latin in list(aksara)[:10]:
        p = contoh / f"{latin}.png"
        isi = f"<img src='{_uri(p.read_bytes(), 'png')}' alt='{latin}'>" if p.exists() else aksara[latin][0]
        ubin += f"<figure>{isi}<figcaption>{latin}</figcaption></figure>"
    hari = list(aksara)[date.today().toordinal() % len(aksara)]
    huruf, kata, arti = aksara[hari]
    st.markdown(
        "<div class='grid'>"
        "<section><h4>Ringkasan</h4><p>Kelas aksara<em>20</em></p><p>Gambar aksara dasar<em>10.270</em></p>"
        f"<p>Validation terbaik<em>{t.acc_val.max():.1%}</em></p></section>"
        f"<section><h4>Akurasi test model</h4>{batang}</section>"
        f"<section class='tengah'><h4>Aksara hari ini</h4><div class='aksara'>{huruf}</div>"
        f"<p class='tengah'><strong>{hari}</strong>, {kata} ({arti})</p></section>"
        f"<section class='lebar'><h4>Contoh tulisan</h4><div class='ubin'>{ubin}</div></section>"
        "<section><h4>Cara belajar</h4><ol><li>Kenali bentuk di menu Belajar.</li>"
        "<li>Tulis di kertas, lalu cek di Pengenalan.</li><li>Uji ingatanmu lewat Kuis.</li></ol></section>"
        "</div>", unsafe_allow_html=True)


def kartu(aksara, latin, kata, arti, contoh):
    gambar = ""
    if contoh.exists():
        data = base64.b64encode(contoh.read_bytes()).decode()
        gambar = f"<img src='data:image/png;base64,{data}' alt='Contoh tulisan {latin}'>"
    st.markdown(f"<div class='kartu'><div class='aksara'>{aksara}</div>{gambar}"
                f"<b>{latin}</b><span>{kata} ({arti})</span></div>", unsafe_allow_html=True)
