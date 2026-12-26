"""Menyalin satu contoh asli per kelas ke assets/ untuk halaman Belajar."""
from pathlib import Path

import kagglehub
from PIL import Image

sumber = Path(kagglehub.dataset_download("hannanhunafa/javanese-script-aksara-jawa-augmented"))
latih = next(p for p in sumber.rglob("train") if p.is_dir())
tujuan = Path(__file__).parent.parent / "assets" / "aksara_examples"
tujuan.mkdir(parents=True, exist_ok=True)
for folder in sorted(p for p in latih.iterdir() if p.is_dir()):
    # nama terpendek = file asli tanpa akhiran augmentasi
    berkas = min(folder.glob("*.png"), key=lambda p: (len(p.name), p.name))
    Image.open(berkas).convert("RGB").save(tujuan / f"{folder.name}.png")
print("Selesai:", tujuan)
