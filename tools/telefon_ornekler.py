"""Yeni telefon fotoğraflarından (data/telefon_yeni) v3'ün doğru ve yanlış tahminlerine örnek pafta çizer.

Girdi: ciktilar/telefon_yeni_tahminleri.csv (tools/telefon_testi.py). Her nesneden en fazla bir fotoğraf alınır.
Çıktı: ciktilar/sekiller/07_telefon_yeni_ornekler.png

Çalıştırma: .venv\\Scripts\\python.exe tools\\telefon_ornekler.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parent.parent
tah = list(csv.DictReader(open(KOK / "ciktilar" / "telefon_yeni_tahminleri.csv", encoding="utf-8")))
nesne = {r["dosya"]: r["nesne"] for r in csv.DictReader(open(KOK / "ciktilar" / "telefon_yeni_etiketleri.csv", encoding="utf-8"))}


def sec(dogru_mu, n=6):
    goruldu, out = set(), []
    for r in tah:
        if (r["v3_tahmin"] == r["gercek"]) == dogru_mu and nesne[r["dosya"]] not in goruldu:
            goruldu.add(nesne[r["dosya"]]); out.append(r)
    return out[:n]


fig, axes = plt.subplots(2, 6, figsize=(13, 6.2))
for satir, liste in enumerate((sec(True), sec(False))):
    for ax, r in zip(axes[satir], liste):
        im = ImageOps.exif_transpose(Image.open(KOK / "data" / "telefon_yeni" / r["dosya"])).convert("RGB")
        k = min(im.size); x, y = (im.width - k) // 2, (im.height - k) // 2
        ax.imshow(im.crop((x, y, x + k, y + k)).resize((300, 300)))
        ok = r["v3_tahmin"] == r["gercek"]
        ax.set_title(f"gerçek: {r['gercek']}\nv3: {r['v3_tahmin']} (%{100 * float(r['v3_guven']):.0f})\neski: {r['eski_tahmin']}",
                     fontsize=7.5, color="#1f6f43" if ok else "#b00020")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#1f6f43" if ok else "#b00020"); s.set_linewidth(2)
fig.suptitle("Eğitimde olmayan 47 ev fotoğrafından örnekler: üstte v3'ün doğruları, altta yanlışları (model gören kare)", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(KOK / "ciktilar" / "sekiller" / "07_telefon_yeni_ornekler.png")
