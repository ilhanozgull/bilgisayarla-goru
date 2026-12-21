"""v3 modeli bozuk çekim koşullarında ne yapıyor? (ışık, bulanıklık, bakış açısı, dönme, örtüşme)

RealWaste DOĞRULAMA setindeki 715 görüntüye yapay bozulma uygulanır ve uygulamadaki TFLite modeli çalıştırılır.
Test seti kullanılmaz: test sonucu yalnız bir kez raporlansın diye bu deney doğrulama setinde yapılır.
Her koşulda iki şey ölçülür:
  dogruluk    : ilk tahmin doğru mu
  emin_degil  : en yüksek olasılık 0,6 eşiğinin altında kalan (uygulamada "Emin değilim" kartı çıkan) görüntü oranı

Ön işleme uygulamadakiyle aynıdır: 524 -> 262 -> 224 (yarılama zinciri), 0-255 float32.

Çalıştırma (koşullar süreçlere bölünür, her parça kendi ara dosyasını yazar):
  sunucu\\.venv\\Scripts\\python.exe tools\\dayaniklilik_testi.py parca=0/4      (0..3 ayrı ayrı)
  sunucu\\.venv\\Scripts\\python.exe tools\\dayaniklilik_testi.py birlestir     -> ciktilar/dayaniklilik_testi_v3.json
"""

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

KOK = Path(__file__).resolve().parents[1]
ARA = KOK / "data" / "dayaniklilik_ara"  # ara dosyalar, git'e girmez
CIKTI = KOK / "ciktilar" / "dayaniklilik_testi_v3.json"
GORUNTU, ESIK = 224, 0.6
SINIFLAR = [s.strip() for s in (KOK / "web" / "model" / "labels.txt").read_text(encoding="utf-8").splitlines() if s.strip()]


# ---------------- Ön işleme (tools/kucultme_testi.py ile aynı) ----------------
def cv_bilinear(dizi, kenar):
    n = dizi.shape[0]
    konum = np.clip((np.arange(kenar) + 0.5) * (n / kenar) - 0.5, 0, n - 1)
    k0 = np.floor(konum).astype(int)
    k1 = np.minimum(k0 + 1, n - 1)
    a = (konum - k0).astype(np.float32)
    d = dizi.astype(np.float32)
    satir = d[k0] * (1 - a)[:, None, None] + d[k1] * a[:, None, None]
    sonuc = satir[:, k0] * (1 - a)[None, :, None] + satir[:, k1] * a[None, :, None]
    return np.clip(np.round(sonuc), 0, 255).astype(np.uint8)


def hazirla(dizi):
    kenar = dizi.shape[0]
    while kenar >= 2 * GORUNTU:
        kenar = round(kenar / 2)
        dizi = cv_bilinear(dizi, kenar)
    return cv_bilinear(dizi, GORUNTU)


# ---------------- Bozulmalar (524x524 uint8 -> 524x524 uint8) ----------------
def isik(k):
    return lambda d: np.clip(d.astype(np.float32) * k, 0, 255).round().astype(np.uint8)


def bulanik(sigma):
    return lambda d: np.asarray(Image.fromarray(d).filter(ImageFilter.GaussianBlur(sigma)))


def _genislet(d):
    """Dönme ve eğiklikte görüntü dışında kalan yerler kenar pikselleriyle (zeminle) doldurulur; yansıtma nesneyi çoğaltıyordu."""
    n = d.shape[0]
    return np.pad(d, ((n - 1, n - 1), (n - 1, n - 1), (0, 0)), mode="edge"), n - 1


def dondur(derece):
    def f(d):
        b, p = _genislet(d)
        n, t = d.shape[0], math.radians(derece)
        c, s, m = math.cos(t), math.sin(t), (n - 1) / 2
        # çıktı (x, y) -> girdi: merkez çevresinde dönme
        kat = (c, s, m + p - c * m - s * m, -s, c, m + p + s * m - c * m)
        return np.asarray(Image.fromarray(b).transform((n, n), Image.AFFINE, kat, Image.BILINEAR))
    return f


def egik(derece, uzaklik=1.6):
    """Kameranın yukarıdan değil 'derece' kadar eğik bakması: düzlemin perspektif izdüşümü.

    uzaklik: kameranın düzleme uzaklığı, görüntü kenarı cinsinden.
    """
    def f(d):
        b, p = _genislet(d)
        n, t = d.shape[0], math.radians(derece)
        m, D = (n - 1) / 2, uzaklik * n
        # Merkezden ölçülen çıktı noktası (u, v), eğik düzlemin şu noktasını görür:
        #   w = cos(t) - (v / D) sin(t);  X = u cos(t) / w;  Y = v / w
        c, s = math.cos(t), math.sin(t)
        g, h, w0 = 0.0, -s / D, c + s * m / D
        a11, a12, a13 = c, (m + p) * h, -c * m + (m + p) * w0
        a21, a22, a23 = 0.0, 1.0 + (m + p) * h, -m + (m + p) * w0
        kat = tuple(k / w0 for k in (a11, a12, a13, a21, a22, a23, g, h))
        return np.asarray(Image.fromarray(b).transform((n, n), Image.PERSPECTIVE, kat, Image.BILINEAR))
    return f


def ortulu(oran):
    """Karenin ortasında, karenin 'oran' kadarını kaplayan, zemin renginde bir parça (nesnenin önünü kapatan engel)."""
    def f(d):
        n = d.shape[0]
        k = round(n * math.sqrt(oran))
        b = (n - k) // 2
        kenar = np.concatenate([d[:20].reshape(-1, 3), d[-20:].reshape(-1, 3), d[:, :20].reshape(-1, 3), d[:, -20:].reshape(-1, 3)])
        y = d.copy()
        y[b:b + k, b:b + k] = np.median(kenar, axis=0)
        return y
    return f


KOSULLAR = {
    "ozgun": lambda d: d,
    "karanlik_50": isik(0.50), "karanlik_25": isik(0.25), "karanlik_10": isik(0.10),
    "parlak_150": isik(1.50),
    "bulanik_3": bulanik(3), "bulanik_6": bulanik(6), "bulanik_12": bulanik(12),
    "egik_30": egik(30), "egik_45": egik(45), "don_45": dondur(45),
    "ortulu_05": ortulu(0.05), "ortulu_10": ortulu(0.10), "ortulu_20": ortulu(0.20),
}


def satirlar():
    return [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "val"]


def oku(dosya):
    return np.asarray(Image.open(KOK / "data" / "realwaste" / "RealWaste" / dosya).convert("RGB"))


def parca_calistir(no, toplam, adet):
    from ai_edge_litert.interpreter import Interpreter

    m = Interpreter(model_path=str(KOK / "web" / "model" / "model_float16.tflite"), num_threads=2)
    m.allocate_tensors()
    gi, ci = m.get_input_details()[0]["index"], m.get_output_details()[0]["index"]
    s = satirlar()[no::toplam][:adet]
    P = np.zeros((len(KOSULLAR), len(s), len(SINIFLAR)), np.float32)
    t0 = time.time()
    for j, r in enumerate(s):
        d = oku(r["dosya"])
        for i, f in enumerate(KOSULLAR.values()):
            m.set_tensor(gi, hazirla(f(d)).astype(np.float32)[None])
            m.invoke()
            P[i, j] = m.get_tensor(ci)[0]
        if (j + 1) % 20 == 0:
            print(f"parça {no}: {j + 1}/{len(s)} görüntü, {time.time() - t0:.0f} sn", flush=True)
    ARA.mkdir(exist_ok=True)
    np.savez(ARA / f"parca_{no}.npz", P=P, dosya=np.array([r["dosya"] for r in s]), y=np.array([SINIFLAR.index(r["sinif"]) for r in s]))
    print(f"parça {no} bitti: {len(s)} görüntü x {len(KOSULLAR)} koşul, {time.time() - t0:.0f} sn")


def birlestir():
    z = [np.load(p) for p in sorted(ARA.glob("parca_*.npz"))]
    P, y = np.concatenate([a["P"] for a in z], 1), np.concatenate([a["y"] for a in z])
    assert len(y) == len(satirlar()) and len(set(np.concatenate([a["dosya"] for a in z]))) == len(y), "eksik ya da çift görüntü"
    bilgi = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))["siniflar"]
    sonuc = {"model": "v3 (web/model/model_float16.tflite)", "bolum": "doğrulama (RealWaste)", "n": len(y), "esik": ESIK,
             "on_isleme": "uygulamanın yarılama zinciri, 524 px'ten", "kosullar": {}}
    for i, ad in enumerate(KOSULLAR):
        t, g = P[i].argmax(1), P[i].max(1)
        dogru, emin = t == y, g >= ESIK
        sonuc["kosullar"][ad] = {
            "dogruluk": round(float(dogru.mean()), 4), "emin_degil": round(float((~emin).mean()), 4),
            "emin_olanlarda_dogruluk": round(float(dogru[emin].mean()), 4) if emin.any() else None,
            "emin_ve_yanlis": round(float((emin & ~dogru).mean()), 4),
            "sinif_duyarliligi": {bilgi[c]["tr"]: round(float(dogru[y == c].mean()), 3) for c in range(len(SINIFLAR))},
        }
    CIKTI.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    for ad, k in sonuc["kosullar"].items():
        print(f"{ad:14s} doğruluk {k['dogruluk']:.3f}  emin değil {k['emin_degil']:.3f}  emin olanlarda {k['emin_olanlarda_dogruluk']}  emin ve yanlış {k['emin_ve_yanlis']:.3f}")


if __name__ == "__main__":
    ARG = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if "birlestir" in sys.argv:
        birlestir()
    elif "parca" in ARG:
        no, toplam = map(int, ARG["parca"].split("/"))
        parca_calistir(no, toplam, int(ARG.get("adet", 10**9)))
    else:
        sys.exit(__doc__)
