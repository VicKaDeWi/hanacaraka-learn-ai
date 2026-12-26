"""Penyeragaman gambar (dipakai training DAN aplikasi) dan augmentasi goresan."""
import numpy as np
from PIL import Image, ImageFilter
from skimage.morphology import skeletonize

UKURAN = 224


def normalisasi(img, tebal=7):
    """Tinta hitam, latar putih, huruf di tengah, tebal goresan seragam."""
    img = img.convert("RGBA")
    abu = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("L")
    tinta = np.asarray(abu) < 160
    if not tinta.any():
        return Image.new("L", (UKURAN, UKURAN), 255)
    ys, xs = np.where(tinta)
    potong = Image.fromarray((tinta[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8))
    skala = 170 / max(potong.size)     # sisi terpanjang huruf selalu 170 piksel
    potong = potong.resize((max(1, round(potong.width * skala)), max(1, round(potong.height * skala))))
    kanvas = Image.new("L", (UKURAN, UKURAN), 0)
    kanvas.paste(potong, ((UKURAN - potong.width) // 2, (UKURAN - potong.height) // 2))
    # Ambil rangka huruf, lalu tebalkan dengan ukuran yang sama untuk semua gambar
    rangka = skeletonize(np.asarray(kanvas) > 90)
    garis = Image.fromarray((rangka * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(tebal))
    return Image.fromarray(255 - np.asarray(garis))


def augmentasi(arr, rng):
    """Meniru tulisan tangan lain: miring, meliuk, tebal berbeda, putus-putus."""
    img = Image.fromarray(arr)
    img = img.rotate(rng.uniform(-10, 10), resample=Image.BILINEAR, fillcolor=255)
    geser = rng.uniform(-0.2, 0.2)
    img = img.transform(img.size, Image.AFFINE, (1, geser, -geser * 112, 0, 1, 0),
                        resample=Image.BILINEAR, fillcolor=255)
    # Liukan: titik-titik kisi 4x4 digeser acak
    t = np.linspace(0, UKURAN, 5).astype(int)
    g = rng.integers(-9, 10, (5, 5, 2))
    mesh = []
    for i in range(4):
        for j in range(4):
            quad = []
            for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                quad += [int(t[b] + g[a, b, 0]), int(t[a] + g[a, b, 1])]
            mesh.append(((int(t[j]), int(t[i]), int(t[j + 1]), int(t[i + 1])), quad))
    img = img.transform(img.size, Image.MESH, mesh, resample=Image.BILINEAR, fillcolor=255)
    pilih = rng.random()
    if pilih < 0.3:
        img = img.filter(ImageFilter.MinFilter(3))   # lebih tebal
    elif pilih < 0.5:
        img = img.filter(ImageFilter.MaxFilter(3))   # lebih tipis
    hasil = np.array(img)
    for _ in range(rng.integers(0, 4)):              # celah kecil pada goresan
        y, x = rng.integers(20, 200, 2)
        hasil[y:y + 6, x:x + 6] = 255
    return hasil
