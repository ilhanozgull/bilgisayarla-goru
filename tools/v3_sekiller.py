"""v3 modelinin RealWaste test sonuçlarından rapor şekillerini ve hata analizi tablolarını üretir.

Girdi: ciktilar/test_olasiliklari_v3.npz (tools/v3_test_olasiliklari.py), ciktilar/kalite_olcumleri.csv,
       ciktilar/test_tahminleri_v3.csv (zemin testinin nesne alanı sütunu için, varsa).
Çıktı: ciktilar/sekiller/07_*.png ve ciktilar/sonuclar_v3_yerel.json

Çalıştırma: .venv\\Scripts\\python.exe tools\\v3_sekiller.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

KOK = Path(__file__).resolve().parent.parent
SEK = KOK / "ciktilar" / "sekiller"
BILGI = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
TR = [s["tr"] for s in BILGI["siniflar"]]
ESIK = BILGI["onerilen_guven_esigi"]
N = len(TR)
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "font.size": 9})

d = np.load(KOK / "ciktilar" / "test_olasiliklari_v3.npz")
dosya, y, P, zemin = d["dosya"], d["gercek"], d["olasilik"], d["zemin"]
t, guven = P.argmax(1), P.max(1)
dogru = t == y
kal = {r["dosya"]: r for r in csv.DictReader(open(KOK / "ciktilar" / "kalite_olcumleri.csv", encoding="utf-8"))}
parlak = np.array([float(kal[f]["parlaklik"]) for f in dosya])
keskin = np.array([float(kal[f]["keskinlik"]) for f in dosya])
alan_yolu = KOK / "ciktilar" / "test_tahminleri_v3.csv"
alan = None
if alan_yolu.exists():
    a = {r["dosya"]: r["nesne_alani"] for r in csv.DictReader(open(alan_yolu, encoding="utf-8"))}
    alan = np.array([float(a[f]) if a.get(f) not in (None, "") else np.nan for f in dosya])

S = {"n": int(len(y)), "dogruluk": float(dogru.mean()), "macro_f1": float(f1_score(y, t, average="macro"))}
Y1 = np.eye(N)[y]
S["macro_auc"] = float(roc_auc_score(Y1, P, average="macro"))
kes, duy, f1, n = precision_recall_fscore_support(y, t, labels=range(N), zero_division=0)
S["sinif"] = {TR[c]: {"kesinlik": round(float(kes[c]), 3), "duyarlilik": round(float(duy[c]), 3), "f1": round(float(f1[c]), 3),
                      "auc": round(float(roc_auc_score(Y1[:, c], P[:, c])), 3), "ap": round(float(average_precision_score(Y1[:, c], P[:, c])), 3),
                      "n": int(n[c])} for c in range(N)}
emin = guven >= ESIK
S["guven"] = {"esik": ESIK, "kapsam": float(emin.mean()), "ustundeki_dogruluk": float(dogru[emin].mean()),
              "altindaki_dogruluk": float(dogru[~emin].mean()), "yanlislarin_ortanca_guveni": float(np.median(guven[~dogru])),
              "dogrularin_ortanca_guveni": float(np.median(guven[dogru])), "emin_ve_yanlis": int((emin & ~dogru).sum())}
KUTU = [s["kutu"] for s in BILGI["siniflar"]]
S["kutu_dogrulugu"] = float(np.mean([KUTU[a] == KUTU[b] for a, b in zip(t, y)]))
cift = Counter((TR[a], TR[b]) for a, b in zip(y[~dogru], t[~dogru]))
S["en_sik_karisma"] = [{"gercek": g, "tahmin": h, "sayi": k} for (g, h), k in cift.most_common(10)]
S["yanlis_sayisi"] = int((~dogru).sum())


def gruplu(deger, sinirlar, adlar):
    out = []
    for (a, b), ad in zip(sinirlar, adlar):
        m = (deger >= a) & (deger < b)
        out.append({"grup": ad, "n": int(m.sum()), "dogruluk": float(dogru[m].mean()) if m.any() else None})
    return out


q = lambda v: np.nanquantile(v, [1 / 3, 2 / 3])
p1, p2 = q(parlak)
k1, k2 = q(keskin)
S["kosul"] = {
    "zemin": [{"grup": {"gri": "gri", "soguk": "soğuk"}[z], "n": int((zemin == z).sum()), "dogruluk": float(dogru[zemin == z].mean())} for z in ("gri", "soguk")],
    "parlaklik": gruplu(parlak, [(0, p1), (p1, p2), (p2, 999)], [f"koyu (<{p1:.0f})", f"orta", f"açık (≥{p2:.0f})"]),
    "keskinlik": gruplu(keskin, [(0, k1), (k1, k2), (k2, 1e9)], [f"düşük (<{k1:.0f})", "orta", f"yüksek (≥{k2:.0f})"]),
}
if alan is not None:
    a1, a2 = q(alan)
    S["kosul"]["nesne_alani"] = gruplu(alan, [(0, a1), (a1, a2), (a2, 2)], [f"küçük (<%{100 * a1:.0f})", "orta", f"büyük (≥%{100 * a2:.0f})"])
    S["kosul"]["nesne_alani_olculemeyen"] = int(np.isnan(alan).sum())

# 1) Karışıklık matrisi
cm = confusion_matrix(y, t, labels=range(N)).astype(float)
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
for i in range(N):
    for j in range(N):
        if cm[i, j]:
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=6.5,
                    color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xticks(range(N), TR, rotation=45, ha="right")
ax.set_yticks(range(N), TR)
ax.set_xlabel("Tahmin edilen sınıf")
ax.set_ylabel("Gerçek sınıf")
ax.set_title(f"v3, RealWaste test seti (satıra göre oran, parantezde sayı)\ndoğruluk {S['dogruluk']:.3f}, macro F1 {S['macro_f1']:.3f}", fontsize=9)
fig.colorbar(im, fraction=0.046)
fig.tight_layout()
fig.savefig(SEK / "07_karisiklik_v3.png")
plt.close(fig)

# 2) ROC ve PR
renk = plt.cm.tab10(np.arange(N))
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
for c in range(N):
    fpr, tpr, _ = roc_curve(Y1[:, c], P[:, c])
    axes[0].plot(fpr, tpr, color=renk[c], lw=1.6, label=f"{TR[c]} (AUC {S['sinif'][TR[c]]['auc']:.3f})")
    pr, rc, _ = precision_recall_curve(Y1[:, c], P[:, c])
    axes[1].plot(rc, pr, color=renk[c], lw=1.6, label=f"{TR[c]} (AP {S['sinif'][TR[c]]['ap']:.3f})")
axes[0].plot([0, 1], [0, 1], ":", color="gray")
axes[0].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı (duyarlılık)", title=f"ROC eğrileri, macro AUC {S['macro_auc']:.3f}")
axes[1].set(xlabel="Duyarlılık", ylabel="Kesinlik", title="Kesinlik-duyarlılık (PR) eğrileri")
for ax in axes:
    ax.legend(fontsize=9, loc="lower right" if ax is axes[0] else "lower left")
    ax.grid(alpha=0.3)
fig.suptitle("v3, RealWaste test seti (her sınıf için bire-karşı-hepsi)", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(SEK / "07_roc_pr_v3.png", dpi=200)
plt.close(fig)

# 3) Örnek tahminler: üstte doğru, altta en emin yanlışlar (kişisel bilgi içeren Paper_56 hariç)
rng = np.random.default_rng(42)
gizli = np.array(["Paper_56." in f for f in dosya])
dogru_ix = []
for c in rng.permutation(N)[:8]:
    aday = np.flatnonzero(dogru & (y == c) & ~gizli)
    dogru_ix.append(int(rng.choice(aday)))
yanlis_ix = [int(i) for i in np.argsort(-guven) if not dogru[i] and not gizli[i]][:8]
fig, axes = plt.subplots(2, 8, figsize=(16, 5.2))
for r, ixs in enumerate((dogru_ix, yanlis_ix)):
    for ax, i in zip(axes[r], ixs):
        ax.imshow(Image.open(KOK / "data" / "realwaste" / "RealWaste" / dosya[i]).convert("RGB").resize((224, 224)))
        ax.set_title(f"gerçek: {TR[y[i]]}\ntahmin: {TR[t[i]]} (%{100 * guven[i]:.0f})", fontsize=7.5,
                     color="#1f6f43" if dogru[i] else "#b00020")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#1f6f43" if dogru[i] else "#b00020"); s.set_linewidth(2)
fig.suptitle("v3: test setinden doğru (üst, rastgele) ve en emin yanlış (alt) tahminler", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(SEK / "07_ornek_tahminler_v3.png")
plt.close(fig)
S["ornek_yanlislar"] = [{"dosya": str(dosya[i]), "gercek": TR[y[i]], "tahmin": TR[t[i]], "guven": round(float(guven[i]), 3)} for i in yanlis_ix]

# 4) Koşullara göre doğruluk
gruplar = [("Zemin tonu", S["kosul"]["zemin"]), ("Parlaklık (üçte bir dilimler)", S["kosul"]["parlaklik"]),
           ("Keskinlik (üçte bir dilimler)", S["kosul"]["keskinlik"])]
if "nesne_alani" in S["kosul"]:
    gruplar.append(("Nesnenin kare içindeki alanı", S["kosul"]["nesne_alani"]))
fig, axes = plt.subplots(1, len(gruplar), figsize=(3.2 * len(gruplar), 3.2), sharey=True)
for ax, (ad, g) in zip(axes, gruplar):
    deg = [x["dogruluk"] for x in g]
    ax.bar(range(len(g)), deg, color="#2f7d4f")
    for i, x in enumerate(g):
        ax.text(i, x["dogruluk"] + 0.01, f"{x['dogruluk']:.3f}\nn={x['n']}", ha="center", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8}, zorder=3)
    ax.set_xticks(range(len(g)), [x["grup"] for x in g], fontsize=7.5)
    ax.set_title(ad, fontsize=9)
    ax.set_ylim(0.6, 1.0)
    ax.axhline(S["dogruluk"], ls=":", color="gray", zorder=1)
axes[0].set_ylabel("Test doğruluğu")
fig.suptitle("v3: görüntü koşullarına göre test doğruluğu (noktalı çizgi: genel)", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(SEK / "07_hata_kosullar_v3.png", dpi=200)
plt.close(fig)

# 5) Güven: doğru ve yanlışların güven dağılımı, eşiğe göre kapsam ve doğruluk
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].hist(guven[dogru], bins=20, range=(0, 1), alpha=0.8, color="#2f7d4f", label=f"doğru ({dogru.sum()})")
axes[0].hist(guven[~dogru], bins=20, range=(0, 1), alpha=0.8, color="#c0392b", label=f"yanlış ({(~dogru).sum()})")
axes[0].axvline(ESIK, ls="--", color="black")
axes[0].set(xlabel="En yüksek olasılık (güven)", ylabel="Görüntü sayısı", title="Doğru ve yanlış tahminlerin güveni", yscale="log")
axes[0].legend(fontsize=8)
esikler = np.linspace(0.3, 0.95, 14)
axes[1].plot(esikler, [(guven >= e).mean() for e in esikler], "o-", color="#5b86b8", label="eşiği geçen oran (kapsam)")
axes[1].plot(esikler, [dogru[guven >= e].mean() for e in esikler], "o-", color="#2f7d4f", label="eşiği geçenlerin doğruluğu")
axes[1].axvline(ESIK, ls="--", color="black")
axes[1].set(xlabel="Güven eşiği", ylabel="Oran", title="Eşik seçimi: kapsam ve doğruluk", ylim=(0.5, 1.01))
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(SEK / "07_guven_v3.png")
plt.close(fig)

(KOK / "ciktilar" / "sonuclar_v3_yerel.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in S.items() if k not in ("sinif",)}, ensure_ascii=False, indent=1))
for c, v in S["sinif"].items():
    print(c, v)
