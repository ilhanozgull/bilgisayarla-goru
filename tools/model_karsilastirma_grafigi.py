"""Bütün modellerin RealWaste doğrulama ve test macro F1'ini tek grafikte gösterir (v3 dahil).

Sayılar defterlerin sonuç dosyalarından okunur: ciktilar/sonuclar_klasik.json (02), sonuclar_derin.json (03),
sonuclar_karsilastirma.json (04), sonuclar_v3.json (06). Çıktı: ciktilar/sekiller/07_model_karsilastirma.png

Çalıştırma: .venv\\Scripts\\python.exe tools\\model_karsilastirma_grafigi.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOK = Path(__file__).resolve().parent.parent
oku = lambda ad: json.loads((KOK / "ciktilar" / f"{ad}.json").read_text(encoding="utf-8"))
k, d, c, v = (oku(f"sonuclar_{a}") for a in ("klasik", "derin", "karsilastirma", "v3"))
AD = {"MobileNetV2 (03)": "MobileNetV2 (ilk tarif)", "Topluluk: ConvNeXtTiny + EfficientNetV2B0 + MobileNetV3Large": "Topluluk (üçlü)",
      "Hibrit: ConvNeXtTiny öznitelik + HOG + renk + SVM": "Hibrit: ConvNeXtTiny + HOG + renk + SVM",
      "Hibrit: ConvNeXtTiny öznitelik + SVM": "Hibrit: ConvNeXtTiny + SVM"}
V3 = "v3 topluluk (uygulamada)"
F1 = {"Klasik: HOG + renk + SVM": (k["deney3_C"][str(k["ayarlar"]["C"])]["dogrulama_macro_f1"], k["test"]["macro_f1"])}
F1 |= {ad: (d["dogrulama"][ad]["macro_f1"], d["test"][ad]["macro_f1"]) for ad in d["test"] if ad.startswith("Küçük")}
F1 |= {AD.get(ad, ad): (c["dogrulama"][ad]["macro_f1"], c["test"][ad]["macro_f1"]) for ad in c["test"]}
F1[V3] = tuple(v["sonuc"][f"v3 | {b} | realwaste"]["macro_f1"] for b in ("val", "test"))
sira = sorted(F1, key=lambda a: F1[a][0])
virgul = lambda x: f"{x:.3f}".replace(".", ",")

plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
fig, ax = plt.subplots(figsize=(8.2, 5.4))
for i, ad in enumerate(sira):
    dog, test = F1[ad]
    if ad == V3:
        ax.axhspan(i - 0.45, i + 0.45, color="#E7F1EA", zorder=0)
    ax.plot([dog, test], [i, i], color="#b8c4bd", lw=2, zorder=1)
    ax.scatter(dog, i, s=62, facecolor="white", edgecolor="#D9822B", lw=2, zorder=3, label="doğrulama" if i == 0 else None)
    ax.scatter(test, i, s=62, color="#2E7D4F", edgecolor="white", lw=1, zorder=4, label="test" if i == 0 else None)
    ax.text(0.955, i, f"{virgul(dog)} / {virgul(test)}", va="center", fontsize=9.5, color="#1d2420", fontweight="bold" if ad == V3 else "normal")
ax.set_yticks(range(len(sira)), sira)
for e in ax.get_yticklabels():
    e.set_fontweight("bold" if e.get_text() == V3 else "normal")
ax.set_xlim(0.55, 0.95)
ax.set_ylim(-0.6, len(sira) - 0.4)
ax.set_xticks([0.6, 0.7, 0.8, 0.9], ["0,6", "0,7", "0,8", "0,9"])
ax.set_xlabel("Macro F1 (RealWaste)")
ax.set_title("Doğrulama ve test macro F1", loc="left")
ax.text(0.955, len(sira) - 0.35, "doğrulama / test", fontsize=9, color="#5d6b63", va="bottom")
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(KOK / "ciktilar" / "sekiller" / "07_model_karsilastirma.png", dpi=200, bbox_inches="tight")
for ad in reversed(sira):
    print(f"{ad:45s} {virgul(F1[ad][0])} {virgul(F1[ad][1])}")
