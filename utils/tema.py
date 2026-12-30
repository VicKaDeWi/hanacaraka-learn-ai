"""Tampilan bernuansa Jawa: warna sogan batik, motif kawung, dan aksara Jawa."""
import base64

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
</style>"""


def pasang_tema():
    st.markdown(_CSS.replace("KAWUNG", KAWUNG), unsafe_allow_html=True)


def spanduk():
    st.markdown("<div class='hero'><div class='jawa'>ꦲꦤꦕꦫꦏ</div>"
                "<div class='judul'>HanacarakaLearn AI</div>"
                "<p>Sugeng rawuh. Ayo sinau aksara Jawa lewat tulisan tanganmu.</p></div>",
                unsafe_allow_html=True)


def kartu(aksara, latin, kata, arti, contoh):
    gambar = ""
    if contoh.exists():
        data = base64.b64encode(contoh.read_bytes()).decode()
        gambar = f"<img src='data:image/png;base64,{data}' alt='Contoh tulisan {latin}'>"
    st.markdown(f"<div class='kartu'><div class='aksara'>{aksara}</div>{gambar}"
                f"<b>{latin}</b><span>{kata} ({arti})</span></div>", unsafe_allow_html=True)
