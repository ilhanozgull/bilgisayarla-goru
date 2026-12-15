"""Zemin testi, 2. adım: model karar verirken nesneye mi zemine mi bakıyor?

Aynı test görüntüleri farklı zeminlerle ve nesnesi silinmiş hâlde modele (uygulamadaki TFLite) verilir.
Maskeler tools/zemin_testi_maske.py çıktısıdır. Sonuçlar: ciktilar/zemin_testi.json ve
ciktilar/test_tahminleri.csv (bütün test görüntülerinin özgün tahminleri).

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\zemin_testi.py <maske klasörü>
"""

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

KOK = Path(__file__).resolve().parent.parent
GIRDI = Path(sys.argv[1])
BILGI = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
SINIF = [s["ad"] for s in BILGI["siniflar"]]
ESIK = BILGI["onerilen_guven_esigi"]

model = Interpreter(model_path=str(KOK / "web" / "model" / "model_float16.tflite"), num_threads=6)
model.allocate_tensors()
GI, CI = model.get_input_details()[0]["index"], model.get_output_details()[0]["index"]


def olasilik(a):
    model.set_tensor(GI, np.clip(np.round(a), 0, 255).astype(np.float32)[None])
    model.invoke()
    return model.get_tensor(CI)[0].copy()


v = np.load(GIRDI / "maskeler.npz")
test = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "test"]
assert [s["dosya"] for s in test] == list(v["dosya"])
resimler = [np.asarray(Image.open(KOK / "data" / "realwaste" / "RealWaste" / s["dosya"]).convert("RGB")
                       .resize((224, 224), Image.BILINEAR, reducing_gap=None)).astype(np.float32) for s in test]
y = np.array([SINIF.index(s["sinif"]) for s in test])
ton = np.array([s["zemin"] for s in test])
uygun = v["uygun"]
zemin_ort = np.array([r[~m].mean(0) if (~m).any() else r.mean((0, 1)) for r, m in zip(resimler, v["maske"])])
TON_ORT = {t: zemin_ort[uygun & (ton == t)].mean(0) for t in ("gri", "soguk")}


def duz(renk):
    return lambda i: np.where(v["maske"][i][..., None], resimler[i], np.array(renk, np.float32))


def ton_degis(i):  # yalnız zemin pikselleri öbür zemin tonuna kaydırılır, doku aynı kalır
    hedef = TON_ORT["soguk" if ton[i] == "gri" else "gri"]
    return np.where(v["maske"][i][..., None], resimler[i], resimler[i] - zemin_ort[i] + hedef)


KOSUL = {
    "ozgun": lambda i: resimler[i],
    "zemin_ton_degisik": ton_degis,
    "zemin_duz_gri": duz([160, 160, 160]),
    "zemin_kahverengi": duz([140, 95, 60]),
    "zemin_yesil": duz([70, 120, 70]),
    "zemin_siyah": duz([25, 25, 25]),
    "nesne_silinmis": lambda i: v["nesnesiz"][i].astype(np.float32),
}
P = {}
for ad, f in KOSUL.items():
    t0 = time.time()
    secim = range(len(test)) if ad == "ozgun" else np.flatnonzero(uygun)
    P[ad] = np.full((len(test), 9), np.nan, np.float32)
    for i in secim:
        P[ad][i] = olasilik(f(i))
    print(f"{ad}: {time.time() - t0:.0f} sn", flush=True)

sonuc = {"n_test": len(test), "n_uygun": int(uygun.sum()), "ozgun_tum_test_dogruluk": float((P["ozgun"].argmax(1) == y).mean()), "kosullar": {}}
u, yu = uygun, y[uygun]
oz = P["ozgun"][u].argmax(1)
for ad in KOSUL:
    p = P[ad][u]
    t, g = p.argmax(1), p.max(1)
    sonuc["kosullar"][ad] = {
        "dogruluk": float((t == yu).mean()), "ozgunle_ayni_tahmin": float((t == oz).mean()),
        "emin_orani": float((g >= ESIK).mean()), "emin_olanlarda_dogruluk": float((t == yu)[g >= ESIK].mean()),
        "dogru_kaybi": int(((oz == yu) & (t != yu)).sum()), "dogru_kazanci": int(((oz != yu) & (t == yu)).sum()),
        "sinif_duyarliligi": {SINIF[c]: float((t[yu == c] == c).mean()) for c in range(9)},
        "tahmin_dagilimi": {SINIF[c]: k for c, k in Counter(t.tolist()).most_common()},
    }
# Nesne silinmişken karşılaştırma için: hiçbir şeye bakmadan ve yalnız zemin tonuna bakarak ulaşılabilecek doğruluk
sonuc["taban_en_cok_sinif"] = float(np.bincount(yu).max() / len(yu))
egitim = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "train"]
kural = {t: SINIF.index(Counter(s["sinif"] for s in egitim if s["zemin"] == t).most_common(1)[0][0]) for t in ("gri", "soguk")}
sonuc["taban_yalniz_zemin_tonu"] = float(np.mean([kural[t] == c for t, c in zip(ton[u], yu)]))
(KOK / "ciktilar" / "zemin_testi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")

with open(KOK / "ciktilar" / "test_tahminleri.csv", "w", newline="", encoding="utf-8") as fp:
    w = csv.writer(fp)
    w.writerow(["dosya", "gercek", "tahmin", "guven", "zemin", "nesne_alani"])
    for i, s in enumerate(test):
        p = P["ozgun"][i]
        w.writerow([s["dosya"], s["sinif"], SINIF[p.argmax()], round(float(p.max()), 4), s["zemin"], round(float(v["maske"][i].mean()), 4) if uygun[i] else ""])
np.savez_compressed(GIRDI / "olasiliklar.npz", **P)

print(f"\ntüm test özgün {sonuc['ozgun_tum_test_dogruluk']:.4f} | uygun {u.sum()} | taban: en çok sınıf {sonuc['taban_en_cok_sinif']:.3f}, yalnız ton {sonuc['taban_yalniz_zemin_tonu']:.3f}")
for ad, k in sonuc["kosullar"].items():
    print(f"{ad:20s} doğruluk {k['dogruluk']:.3f}  aynı {k['ozgunle_ayni_tahmin']:.3f}  emin {k['emin_orani']:.3f} (doğr. {k['emin_olanlarda_dogruluk']:.3f})  -{k['dogru_kaybi']} +{k['dogru_kazanci']}")
    print("    ", {a[:6]: round(d, 2) for a, d in k["sinif_duyarliligi"].items()})
print("nesne silinmiş tahminler", sonuc["kosullar"]["nesne_silinmis"]["tahmin_dagilimi"])
