"""Ev fotoğraflarındaki düşüşün nedeni karanlık ya da uzak çekim mi?

103 telefon fotoğrafı (ciktilar/telefon_etiketleri.csv) aynen, parlaklığı RealWaste ortalamasına çekilerek ve ortadan daha
yakın kırpılarak eski modele ve v2'ye verilir. v3 bu fotoğraflarla eğitildiği için burada yok.
Çıktı: ciktilar/telefon_parlaklik_testi.json

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\telefon_parlaklik_testi.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parent.parent
BILGI = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
SINIF = [s["ad"] for s in BILGI["siniflar"]]
KLASOR = {"karton": "Cardboard", "yemek": "Food Organics", "cam": "Glass", "metal": "Metal", "diger": "Miscellaneous Trash",
          "kagit": "Paper", "plastik": "Plastic", "tekstil": "Textile Trash", "bitki": "Vegetation"}
kalite = [float(r["parlaklik"]) for r in csv.DictReader(open(KOK / "ciktilar" / "kalite_olcumleri.csv", encoding="utf-8"))]
HEDEF = float(np.mean(kalite))  # RealWaste'in ortalama parlaklığı
etiket = list(csv.DictReader(open(KOK / "ciktilar" / "telefon_etiketleri.csv", encoding="utf-8")))
y = np.array([SINIF.index(KLASOR[e["sinif"]]) for e in etiket])


def kare(yol, oran=1.0):
    r = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    k = round(min(r.size) * oran)
    a, b = (r.width - k) // 2, (r.height - k) // 2
    return np.asarray(r.crop((a, b, a + k, b + k)).resize((224, 224), Image.BILINEAR, reducing_gap=None), np.float32)


def gri(x):
    return float((x @ np.array([0.299, 0.587, 0.114], np.float32)).mean())


def aydinlat(x):
    return np.clip(np.round(x * (HEDEF / gri(x))), 0, 255).astype(np.float32)


yollar = [KOK / "data" / "telefon" / e["dosya"] for e in etiket]
tam = [kare(p) for p in yollar]
VARYANT = {"özgün": tam, "parlaklık düzeltilmiş": [aydinlat(x) for x in tam], "ortadan %80 kırpılmış": [kare(p, 0.8) for p in yollar],
           "ortadan %60 kırpılmış": [kare(p, 0.6) for p in yollar], "parlaklık + %80 kırpma": [aydinlat(kare(p, 0.8)) for p in yollar]}
sonuc = {"n": len(y), "telefon_ortalama_parlaklik": round(float(np.mean([gri(x) for x in tam])), 1),
         "realwaste_ortalama_parlaklik": round(HEDEF, 1), "dogruluk": {}}
for ad, yol in (("eski", "models/eski/model_float16.tflite"), ("v2", "models/v2/model_float16.tflite")):
    m = Interpreter(model_path=str(KOK / yol), num_threads=4)
    m.allocate_tensors()
    gi, ci = m.get_input_details()[0]["index"], m.get_output_details()[0]["index"]
    sonuc["dogruluk"][ad] = {}
    for v, girdiler in VARYANT.items():
        t = []
        for x in girdiler:
            m.set_tensor(gi, x[None])
            m.invoke()
            t.append(int(m.get_tensor(ci)[0].argmax()))
        sonuc["dogruluk"][ad][v] = round(float((np.array(t) == y).mean()), 4)
(KOK / "ciktilar" / "telefon_parlaklik_testi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
