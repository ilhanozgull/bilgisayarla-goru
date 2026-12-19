"""Telefondaki küçültme yöntemi doğru mu? 714 test görüntüsüyle sınama.

Android'de fotoğrafı küçülten araç (expo-image-manipulator) bilinear örnekleme
yapar ama antialias uygulamaz. Telefon fotoğrafı ~3000 piksel olduğu için tek
adımda 224'e indirmek bilgi kaybı ve titreşim (aliasing) yaratır. Önlem: resmi
önce 2'şer 2'şer yarılamak (her yarılama 2x2 ortalaması alır), sonra 224'e inmek.

Varyantlar (hepsi aynı TFLite modeliyle):
  ref_pil        : sunucudaki yöntem (PIL bilinear, antialiaslı)        524 -> 224
  dogrudan_524   : Android gibi antialiassız bilinear                   524 -> 224
  yarilama_524   : uygulamanın yöntemi, test görüntüsünde               524 -> 262 -> 224
  buyuk_pil      : telefon boyu (2096 px) + antialiaslı                2096 -> 224
  buyuk_dogrudan : telefon boyu + antialiassız tek adım (kötü durum)   2096 -> 224
  buyuk_yarilama : telefon boyu + uygulamanın yöntemi     2096 -> 1048 -> 524 -> 262 -> 224

Telefon boyu, 524'lük test görüntüsünün LANCZOS ile 4 kat büyütülmesiyle taklit edilir.
Android'in Bitmap.createScaledBitmap(..., filter=true) davranışı numpy ile taklit
edilir: piksel merkezli bilinear örnekleme, kenarda kenetleme, her adımdan sonra
8 bite yuvarlama (Android her adımda 8 bitlik bitmap üretir).

İlk koşu (5 Aralık) test setinde ve o günkü modelleydi (models/eski): ciktilar/kucultme_testi.json. Yöntem seçimi test setine
dayanmasın diye 18 Aralık'ta v3 ile doğrulama setinde tekrarlandı: bolum=val cikti=kucultme_testi_dogrulama_v3.json

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\kucultme_testi.py [bolum=val] [cikti=ad.json] [adet=100]
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
ARG = dict(a.split("=", 1) for a in sys.argv[1:])
BOLUM, CIKTI = ARG.get("bolum", "test"), ARG.get("cikti", "kucultme_testi.json")
GORUNTU = 224
model = Interpreter(model_path=str(KOK / "sunucu" / "model" / "model_float16.tflite"), num_threads=4)
model.allocate_tensors()
GIRIS, CIKIS = model.get_input_details()[0], model.get_output_details()[0]
SINIFLAR = [s.strip() for s in (KOK / "sunucu" / "model" / "labels.txt").read_text(encoding="utf-8").splitlines() if s.strip()]


def yarilama_zinciri(kenar: int) -> list[int]:
    """Uygulamadaki kuralın aynısı: kenar 448'den büyük-eşitse yarıya indir, sonra 224."""
    boyutlar = []
    while kenar >= 2 * GORUNTU:
        kenar = round(kenar / 2)
        boyutlar.append(kenar)
    return boyutlar + [GORUNTU]


def cv_bilinear(dizi: np.ndarray, kenar: int) -> np.ndarray:
    """Antialiassız bilinear (Android createScaledBitmap / cv2 INTER_LINEAR gibi), kare görüntü için."""
    n = dizi.shape[0]
    konum = np.clip((np.arange(kenar) + 0.5) * (n / kenar) - 0.5, 0, n - 1)
    k0 = np.floor(konum).astype(int)
    k1 = np.minimum(k0 + 1, n - 1)
    a = (konum - k0).astype(np.float32)
    d = dizi.astype(np.float32)
    satir = d[k0] * (1 - a)[:, None, None] + d[k1] * a[:, None, None]          # dikey
    sonuc = satir[:, k0] * (1 - a)[None, :, None] + satir[:, k1] * a[None, :, None]  # yatay
    return np.clip(np.round(sonuc), 0, 255).astype(np.uint8)


def yarila(dizi: np.ndarray) -> np.ndarray:
    for k in yarilama_zinciri(dizi.shape[0]):
        dizi = cv_bilinear(dizi, k)
    return dizi


def pil_bilinear(resim: Image.Image) -> np.ndarray:
    return np.asarray(resim.resize((GORUNTU, GORUNTU), Image.BILINEAR, reducing_gap=None))


def tahmin(dizi: np.ndarray) -> int:
    x = dizi.astype(np.uint8).astype(np.float32)[None]
    model.set_tensor(GIRIS["index"], x)
    model.invoke()
    return int(np.argmax(model.get_tensor(CIKIS["index"])[0]))


satirlar = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == BOLUM]
if "adet" in ARG:
    satirlar = satirlar[: int(ARG["adet"])]
VARYANT = ["ref_pil", "dogrudan_524", "yarilama_524", "buyuk_pil", "buyuk_dogrudan", "buyuk_yarilama"]
dogru = {v: 0 for v in VARYANT}
t0 = time.time()
for i, s in enumerate(satirlar, 1):
    resim = Image.open(KOK / "data" / "realwaste" / "RealWaste" / s["dosya"]).convert("RGB")
    dizi = np.asarray(resim)
    buyuk_resim = resim.resize((resim.width * 4, resim.height * 4), Image.LANCZOS)
    buyuk = np.asarray(buyuk_resim)
    girdiler = {
        "ref_pil": pil_bilinear(resim),
        "dogrudan_524": cv_bilinear(dizi, GORUNTU),
        "yarilama_524": yarila(dizi),
        "buyuk_pil": pil_bilinear(buyuk_resim),
        "buyuk_dogrudan": cv_bilinear(buyuk, GORUNTU),
        "buyuk_yarilama": yarila(buyuk),
    }
    gercek = SINIFLAR.index(s["sinif"])
    for v, g in girdiler.items():
        dogru[v] += tahmin(g) == gercek
    if i % 100 == 0:
        print(f"{i}/{len(satirlar)} ({time.time() - t0:.0f} sn) " + ", ".join(f"{v} {dogru[v] / i:.3f}" for v in VARYANT), flush=True)

n = len(satirlar)
sonuc = {v: round(dogru[v] / n, 4) for v in VARYANT}
print("\nSONUÇ (doğruluk, n=%d):" % n)
for v in VARYANT:
    print(f"  {v:15s} {sonuc[v]:.4f}")
print("Yarılama zinciri örnekleri:", {k: yarilama_zinciri(k) for k in (524, 2096, 3024, 4000)})
(KOK / "ciktilar" / CIKTI).write_text(json.dumps({"bolum": BOLUM, "n": n, "dogruluk": sonuc}, indent=2), encoding="utf-8")
