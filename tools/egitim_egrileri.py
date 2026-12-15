"""Topluluğun iki üyesinin eğitim ve doğrulama eğrilerini tek grafikte çizer.

Sayılar 04 defterinin Drive'a kaydettiği eğitim geçmişinden gelir (ciktilar/egitim_gecmisi/),
model yeniden eğitilmez.

Çalıştırma: .venv\\Scripts\\python.exe tools\\egitim_egrileri.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent.parent
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})

fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
for satir, ad in zip(axes, ("ConvNeXtTiny", "EfficientNetV2B0")):
    b = json.loads((KOK / "ciktilar" / "egitim_gecmisi" / f"aday_{ad}_bilgi.json").read_text(encoding="utf-8"))
    g = b["gecmis"]
    tur = np.arange(1, len(g["loss"]) + 1)
    secilen = int(np.argmin(g["val_loss"])) + 1  # erken durdurma bu turun ağırlıklarını geri yükler
    for ax, anahtar, baslik, birim in ((satir[0], "accuracy", "doğruluk", "Doğruluk"), (satir[1], "loss", "kayıp", "Kayıp")):
        ax.plot(tur, g[anahtar], color="#2E7D4F", lw=2, label="eğitim (artırmalı görüntülerde)")
        ax.plot(tur, g["val_" + anahtar], color="#D9822B", lw=2, label="doğrulama")
        ax.axvline(b["asama1_tur"] + 0.5, color="#777", ls="--", lw=1, label="ince ayar başlıyor")
        ax.axvline(secilen, color="#1E63B5", ls=":", lw=1.6, label=f"seçilen tur ({secilen})")
        ax.set_title(f"{ad}: {baslik}")
        ax.set_xlabel("Tur (epoch)")
        ax.set_ylabel(birim)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    satir[0].set_ylim(0.4, 1.02)
    satir[1].set_ylim(0, 1.75)
fig.tight_layout()
fig.savefig(KOK / "ciktilar" / "sekiller" / "04_egriler_egitim_dogrulama.png", dpi=150, bbox_inches="tight")
