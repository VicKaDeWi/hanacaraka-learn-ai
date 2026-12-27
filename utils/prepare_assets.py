"""Menyalin satu contoh asli per aksara dari BAJA ke assets/ untuk halaman Belajar."""
from pathlib import Path

import kagglehub
from PIL import Image

sumber = Path(kagglehub.dataset_download("pratamas/baja-dataset"))
dasar = next(sumber.rglob("aksara-dasar"))
tujuan = Path(__file__).parent.parent / "assets" / "aksara_examples"
tujuan.mkdir(parents=True, exist_ok=True)

jumlah = 0
for folder in sorted(p for p in dasar.iterdir() if p.is_dir()):
    asli = sorted(p for p in folder.glob("*.png") if not p.name.startswith("aug_"))
    img = Image.open(asli[0]).convert("RGBA")
    latar = Image.new("RGBA", img.size, "white")
    hasil = Image.alpha_composite(latar, img).convert("RGB").resize((224, 224))
    hasil.save(tujuan / f"{folder.name}.png")
    jumlah += 1
print("Selesai:", jumlah, "aksara")