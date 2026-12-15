"""Telefonla çekilen fotoğraflarda bir ya da birden çok TFLite modelini sınar.

Varsayılan küme "telefon": fotoğraflar data/telefon, etiketler ciktilar/telefon_etiketleri.csv. Başka küme için
kume=telefon_yeni verilir (data/telefon_yeni, ciktilar/telefon_yeni_etiketleri.csv; aynı sütunlar). Etiketler modellerin tahminlerine bakılmadan verildi.
Ön işleme web demosuyla aynı. Aynı nesnenin birden çok fotoğrafı olduğu için doğruluk hem fotoğraf hem nesne
başına (nesnenin fotoğraflarındaki oranların ortalaması) verilir.

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\telefon_testi.py [kume=telefon_yeni] eski=web/model/model_float16.tflite v3=models/v3/model_float16.tflite
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parent.parent
BILGI = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
SINIF, TR, KUTU = ([s[k] for s in BILGI["siniflar"]] for k in ("ad", "tr", "kutu"))
KLASOR = {"karton": "Cardboard", "yemek": "Food Organics", "cam": "Glass", "metal": "Metal", "diger": "Miscellaneous Trash",
          "kagit": "Paper", "plastik": "Plastic", "tekstil": "Textile Trash", "bitki": "Vegetation"}
ESIK = BILGI["onerilen_guven_esigi"]

KUME = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("kume=")), "telefon")
etiket = list(csv.DictReader(open(KOK / "ciktilar" / f"{KUME}_etiketleri.csv", encoding="utf-8")))
y = np.array([SINIF.index(KLASOR[e["sinif"]]) for e in etiket])
ambalaj = np.array([e["ambalaj"] == "1" for e in etiket])
zemin = np.array([e["zemin"] for e in etiket])
nesne = np.array([e["nesne"] for e in etiket])


def hazirla(yol):
    r = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    k = min(r.size)
    x, yy = (r.width - k) // 2, (r.height - k) // 2
    return np.asarray(r.crop((x, yy, x + k, yy + k)).resize((224, 224), Image.BILINEAR, reducing_gap=None), np.float32)[None]


girdiler = [hazirla(KOK / "data" / KUME / e["dosya"]) for e in etiket]


def nesne_basina(dogru, maske):
    g = defaultdict(list)
    for n, d in zip(nesne[maske], dogru[maske]):
        g[n].append(d)
    return float(np.mean([np.mean(v) for v in g.values()]))


sonuc, tahminler = {}, {}
for arg in (a for a in sys.argv[1:] if not a.startswith("kume=")):
    ad, yol = arg.split("=", 1)
    m = Interpreter(model_path=str(KOK / yol), num_threads=6)
    m.allocate_tensors()
    gi, ci = m.get_input_details()[0]["index"], m.get_output_details()[0]["index"]
    P = []
    for x in girdiler:
        m.set_tensor(gi, x)
        m.invoke()
        P.append(m.get_tensor(ci)[0].copy())
    P = np.array(P)
    t, guven = P.argmax(1), P.max(1)
    dogru, emin = t == y, guven >= ESIK
    kutu = np.array([KUTU[a] == KUTU[b] for a, b in zip(t, y)])
    tum = np.ones(len(y), bool)
    s = {"n": len(y), "nesne": len(set(nesne)), "dogruluk": float(dogru.mean()), "nesne_basina": nesne_basina(dogru, tum),
         "kutu_dogrulugu": float(kutu.mean()), "emin_orani": float(emin.mean()), "emin_olanlarda_dogruluk": float(dogru[emin].mean()),
         "emin_ve_yanlis": int((emin & ~dogru).sum()),
         "ambalaj_haric": {"n": int((~ambalaj).sum()), "dogruluk": float(dogru[~ambalaj].mean()), "nesne_basina": nesne_basina(dogru, ~ambalaj)},
         "ambalaj": {"n": int(ambalaj.sum()), "dogruluk": float(dogru[ambalaj].mean())},
         "zemin": {z: float(dogru[zemin == z].mean()) for z in sorted(set(zemin))},
         "sinif": {TR[c]: f"{int(dogru[y == c].sum())}/{int((y == c).sum())}" for c in sorted(set(y))}}
    sonuc[ad], tahminler[ad] = s, (t, guven)
    print(f"\n== {ad}\n" + json.dumps(s, ensure_ascii=False, indent=1))
    for n in dict.fromkeys(nesne):
        k = np.flatnonzero(nesne == n)
        print(f"  {n:24s} {TR[y[k[0]]]:11s} {int(dogru[k].sum())}/{len(k)}  " + ", ".join(f"{TR[c]}×{a}" for c, a in Counter(t[k].tolist()).most_common()))

(KOK / "ciktilar" / f"{KUME}_testi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
with open(KOK / "ciktilar" / f"{KUME}_tahminleri.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dosya", "gercek"] + [b for ad in tahminler for b in (f"{ad}_tahmin", f"{ad}_guven")])
    for i, e in enumerate(etiket):
        w.writerow([e["dosya"], TR[y[i]]] + [b for t, g in tahminler.values() for b in (TR[t[i]], round(float(g[i]), 3))])
