"""Test sonuçlarının %95 güven aralığı (bootstrap) ve klasik temel yöntemle eşleştirilmiş fark.

Model yeniden çalıştırılmaz; test setinin KAYITLI tahminleri kullanılır:
  v3 (uygulamadaki TFLite) : ciktilar/test_olasiliklari_v3.npz
  klasik temel yöntem      : kayıtlı öznitelikler (ciktilar/klasik_oznitelikler/oznitelik_yok.npz) ile 02 defterindeki SVM aynı
                             ayarlarla yeniden kurulur; doğruluk ve macro F1 sonuclar_klasik.json ile aynı çıkmazsa durur.

İki tür yeniden örnekleme (10.000 tekrar, tohum 42):
  goruntu : 714 test görüntüsü tek tek çekilir
  grup    : aynı nesnenin fotoğrafları bağımsız olmadığı için benzerlik grupları (splits.csv) bütün olarak çekilir
Çıktı: ciktilar/guven_araligi_v3.json

Çalıştırma: .venv\\Scripts\\python.exe tools\\guven_araligi.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

KOK = Path(__file__).resolve().parents[1]
CIK = KOK / "ciktilar"
TEKRAR, N = 10_000, 9
satir = {r["dosya"]: r for r in csv.DictReader(open(CIK / "splits.csv", encoding="utf-8"))}
SINIF = sorted({r["sinif"] for r in satir.values()})  # labels.txt ile aynı sıra (alfabetik)

d = np.load(CIK / "test_olasiliklari_v3.npz")
dosya, y, t_v3 = d["dosya"], d["gercek"], d["olasilik"].argmax(1)
assert all(SINIF[a] == satir[str(f)]["sinif"] for a, f in zip(y, dosya)), "sınıf sırası uyuşmuyor"

# Klasik temel yöntem: 02 defterindeki SVM (HOG + renk, C=3, gamma=scale, balanced). Defterdeki gibi her öznitelik bloğu
# eğitim setiyle standartlaştırılır ve boyutunun kareköküne bölünür (1.764 sayılık HOG 64 sayılık rengi ezmesin diye).
o = np.load(CIK / "klasik_oznitelikler" / "oznitelik_yok.npz")
ad = [str(f) for f in o["dosya"]]
yer = {f: i for i, f in enumerate(ad)}
egitim = [i for i, f in enumerate(ad) if satir[f]["bolum"] == "train"]
X = np.hstack([StandardScaler().fit(b[egitim]).transform(b) / np.sqrt(b.shape[1]) for b in (o["hog"], o["renk"])]).astype(np.float32)
m = SVC(C=3, gamma="scale", class_weight="balanced").fit(X[egitim], [SINIF.index(satir[ad[i]]["sinif"]) for i in egitim])
t_kl = m.predict(X[[yer[str(f)] for f in dosya]])
kayit = json.loads((CIK / "sonuclar_klasik.json").read_text(encoding="utf-8"))["test"]
assert abs((t_kl == y).mean() - kayit["dogruluk"]) < 1e-9 and abs(f1_score(y, t_kl, average="macro") - kayit["macro_f1"]) < 1e-9, "klasik sonuç kayıttakiyle aynı değil"


def olcut(agirlik, t):
    """Ağırlıklı (tekrar x görüntü) doğruluk ve macro F1; ağırlık = görüntünün örnekte kaç kez geçtiği."""
    dog = (agirlik * (t == y)).sum(1) / agirlik.sum(1)
    f1 = np.zeros((len(agirlik), N))
    for c in range(N):
        tp = agirlik[:, (y == c) & (t == c)].sum(1)
        f1[:, c] = 2 * tp / np.maximum(agirlik[:, y == c].sum(1) + agirlik[:, t == c].sum(1), 1)
    return dog, f1.mean(1), f1


def ozet(deger, a):
    return {"deger": round(float(deger), 6), "alt": round(float(np.percentile(a, 2.5)), 6), "ust": round(float(np.percentile(a, 97.5)), 6)}


rng = np.random.default_rng(42)
gruplar = [np.flatnonzero(np.array([satir[str(f)]["grup"] for f in dosya]) == g) for g in sorted({satir[str(f)]["grup"] for f in dosya}, key=int)]
G = np.zeros((len(gruplar), len(y)))
for i, g in enumerate(gruplar):
    G[i, g] = 1
bir = np.ones((1, len(y)))
sonuc = {"tekrar": TEKRAR, "tohum": 42, "n_goruntu": len(y), "n_grup": len(gruplar), "guven": 0.95}
for tur, birim, agirlik_yap in (("goruntu", len(y), lambda s: s), ("grup", len(gruplar), lambda s: s @ G)):
    dv, fv, sv, dk, fk = [], [], [], [], []
    for _ in range(TEKRAR // 1000):  # bellek için 1000'lik parçalar
        sec = rng.multinomial(birim, np.full(birim, 1 / birim), size=1000).astype(float)
        w = agirlik_yap(sec)
        a, b, c = olcut(w, t_v3)
        dv.append(a); fv.append(b); sv.append(c)
        a, b, _ = olcut(w, t_kl)
        dk.append(a); fk.append(b)
    dv, fv, sv, dk, fk = (np.concatenate(k) for k in (dv, fv, sv, dk, fk))
    (a0, f0, s0), (a1, f1, _) = olcut(bir, t_v3), olcut(bir, t_kl)
    sonuc[tur] = {
        "v3": {"dogruluk": ozet(a0[0], dv), "macro_f1": ozet(f0[0], fv)},
        "klasik": {"dogruluk": ozet(a1[0], dk), "macro_f1": ozet(f1[0], fk)},
        "fark_v3_eksi_klasik": {"dogruluk": ozet(a0[0] - a1[0], dv - dk), "macro_f1": ozet(f0[0] - f1[0], fv - fk)},
        "v3_sinif_f1": {SINIF[c]: ozet(s0[0, c], sv[:, c]) for c in range(N)},
    }
(CIK / "guven_araligi_v3.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
