"""Gruplama eşiklerini karşılaştırır (01_veri_hazirlama defterinin 5. adımındaki öznitelikleri kullanır).

Kullanim: .venv/Scripts/python.exe tools/esik_tarama.py
Her seçenek için: grup sayısı, en büyük gruplar, gözle doğrulanmış aynı-nesne çiftlerinden kaçı yakalandı,
bölme dengesi ve test-eğitim benzerliği.

Not: Bu tarama eşik seçimi sırasında scikit-learn StratifiedGroupKFold ile yapıldı (28 Kasım). Defterdeki resmi
bölme artık kendi grup_bolme fonksiyonumuzla yapılıyor; buradaki denge sayıları yalnız eşikleri karşılaştırmak içindir.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
E = np.load(ROOT / "ciktilar" / "embeddings_mobilenetv2.npy")
dosyalar = (ROOT / "ciktilar" / "embeddings_dosyalar.txt").read_text(encoding="utf-8").splitlines()
df = pd.DataFrame({"dosya": dosyalar})
df["sinif"] = df["dosya"].str.split("/").str[0]
df["no"] = df["dosya"].str.extract(r"_(\d+)\.jpg$").astype(int)
siniflar = sorted(df["sinif"].unique())
y = df["sinif"].map({c: i for i, c in enumerate(siniflar)}).to_numpy()
no = df["no"].to_numpy()
ix = {f: i for i, f in enumerate(dosyalar)}
S = E @ E.T
np.fill_diagonal(S, -1.0)
ust_i, ust_j = np.triu_indices(len(df), k=1)
ust_s = S[ust_i, ust_j]
ust_ayni = y[ust_i] == y[ust_j]
ust_fark = np.abs(no[ust_i] - no[ust_j])

# Gözle doğrulanmış aynı nesne çiftleri (veri_kontrol paftaları ve eşik paftalarından)
AYNI = [
    ("Plastic/Plastic_688.jpg", "Plastic/Plastic_733.jpg"), ("Cardboard/Cardboard_132.jpg", "Cardboard/Cardboard_158.jpg"),
    ("Metal/Metal_655.jpg", "Metal/Metal_658.jpg"), ("Plastic/Plastic_1.jpg", "Plastic/Plastic_2.jpg"),
    ("Plastic/Plastic_29.jpg", "Plastic/Plastic_30.jpg"), ("Metal/Metal_3.jpg", "Metal/Metal_5.jpg"),
    ("Food Organics/Food Organics_81.jpg", "Food Organics/Food Organics_82.jpg"),
    ("Cardboard/Cardboard_94.jpg", "Cardboard/Cardboard_95.jpg"), ("Paper/Paper_55.jpg", "Paper/Paper_56.jpg"),
    ("Metal/Metal_456.jpg", "Metal/Metal_513.jpg"), ("Cardboard/Cardboard_443.jpg", "Cardboard/Cardboard_444.jpg"),
    ("Plastic/Plastic_72.jpg", "Plastic/Plastic_73.jpg"), ("Textile Trash/Textile Trash_304.jpg", "Textile Trash/Textile Trash_305.jpg"),
    ("Metal/Metal_385.jpg", "Metal/Metal_386.jpg"), ("Plastic/Plastic_474.jpg", "Plastic/Plastic_475.jpg"),
]
AYNI = [(ix[a], ix[b]) for a, b in AYNI]


def grupla(t_yuksek, t_ardisik, k_ardisik, t_yakin=None, k_yakin=None):
    sec = ust_s >= t_yuksek
    sec |= ust_ayni & (ust_fark <= k_ardisik) & (ust_s >= t_ardisik)
    if t_yakin is not None:
        sec |= ust_ayni & (ust_fark <= k_yakin) & (ust_s >= t_yakin)
    ebeveyn = np.arange(len(df))

    def kok(a):
        while ebeveyn[a] != a:
            ebeveyn[a] = ebeveyn[ebeveyn[a]]
            a = ebeveyn[a]
        return a

    for a, b in zip(ust_i[sec], ust_j[sec]):
        ra, rb = kok(a), kok(b)
        if ra != rb:
            ebeveyn[max(ra, rb)] = min(ra, rb)
    return np.unique([kok(i) for i in range(len(df))], return_inverse=True)[1], int(sec.sum())


def bol(grup, seed=42):
    katman = np.full(len(df), -1)
    for k, (_, t) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(np.zeros(len(df)), y, grup)):
        katman[t] = k
    return np.where(katman <= 2, "test", np.where(katman <= 5, "val", "train"))


SECENEKLER = {
    "A 0.90/0.80/k3 (ilk)": (0.90, 0.80, 3),
    "B 0.90/0.70/k3": (0.90, 0.70, 3),
    "C 0.85/0.70/k3": (0.85, 0.70, 3),
    "D 0.85/0.65/k5": (0.85, 0.65, 5),
    "E 0.88/0.70/k3 + yakin 0.83/k50": (0.88, 0.70, 3, 0.83, 50),
    "F 0.85/0.70/k5": (0.85, 0.70, 5),
}


def tara():
    satirlar = []
    for ad, p in SECENEKLER.items():
        grup, n_cift = grupla(*p)
        boyut = np.bincount(grup)
        bolum = bol(grup)
        test, egitim = np.nonzero(bolum == "test")[0], np.nonzero(bolum == "train")[0]
        nn = S[np.ix_(test, egitim)].max(1)
        pay = pd.crosstab(df["sinif"], bolum, normalize="index")["test"] * 100
        satirlar.append({
            "secenek": ad, "cift": n_cift, "grup": len(boyut), "coklu_grup": int((boyut > 1).sum()),
            "coklu_gor": int(boyut[boyut > 1].sum()), "en_buyuk_5": sorted(boyut, reverse=True)[:5],
            "ayni_yakalanan": f"{sum(grup[a] == grup[b] for a, b in AYNI)}/{len(AYNI)}",
            "test_pay_min_max": f"{pay.min():.1f}-{pay.max():.1f}",
            "test>=0.85": int((nn >= 0.85).sum()), "test>=0.80": int((nn >= 0.80).sum()),
        })
    pd.set_option("display.width", 250)
    print(pd.DataFrame(satirlar).to_string(index=False))


if __name__ == "__main__":
    tara()
