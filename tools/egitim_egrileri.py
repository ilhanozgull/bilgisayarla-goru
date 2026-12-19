"""Topluluğun iki üyesinin eğitim ve doğrulama eğrilerini tek grafikte çizer (ilk topluluk ve v3).

Sayılar 04 ve 06 defterlerinin Drive'a kaydettiği eğitim geçmişinden gelir (ciktilar/egitim_gecmisi/),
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
plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 10.5, "font.size": 10})

# önek, çıktı dosyası, başlık eki, doğrulama setinin adı
KUMELER = (("aday", "04_egriler_egitim_dogrulama.png", "", "doğrulama (RealWaste)"),
           ("v3", "06_egriler_egitim_dogrulama.png", " v3", "doğrulama (RealWaste + ek veri + TACO)"))

for onek, dosya, ek, dogrulama_adi in KUMELER:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6))
    for satir, ad in zip(axes, ("ConvNeXtTiny", "EfficientNetV2B0")):
        b = json.loads((KOK / "ciktilar" / "egitim_gecmisi" / f"{onek}_{ad}_bilgi.json").read_text(encoding="utf-8"))
        g = b["gecmis"]
        tur = np.arange(1, len(g["loss"]) + 1)
        secilen = int(np.argmin(g["val_loss"])) + 1  # erken durdurma bu turun ağırlıklarını geri yükler
        for ax, anahtar, baslik, birim in ((satir[0], "accuracy", "doğruluk", "Doğruluk"), (satir[1], "loss", "kayıp", "Kayıp")):
            ax.plot(tur, g[anahtar], color="#2E7D4F", lw=2, label="eğitim (artırmalı görüntülerde)")
            ax.plot(tur, g["val_" + anahtar], color="#D9822B", lw=2, label=dogrulama_adi)
            ax.axvline(b["asama1_tur"] + 0.5, color="#777", ls="--", lw=1, label="ince ayar başlıyor")
            ax.axvline(secilen, color="#1E63B5", ls=":", lw=1.8, label="seçilen tur")
            ax.set_title(f"{ad}{ek}: {baslik}" + (f" (seçilen tur {secilen})" if anahtar == "accuracy" else ""))
            ax.set_xlabel("Tur (epoch)")
            ax.set_ylabel(birim)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        satir[0].set_ylim(0.4, 1.02)
        satir[1].set_ylim(0, 1.75)
        print(f"{onek} {ad}: seçilen tur {secilen}, eğitim {g['accuracy'][secilen - 1]:.3f}, doğrulama {g['val_accuracy'][secilen - 1]:.3f}")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(KOK / "ciktilar" / "sekiller" / dosya, dpi=200)
    plt.close(fig)
