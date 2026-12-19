"""Güven eşiğini (0,6) RealWaste doğrulama setinde sınar.

Eşik 03 defterinde ilk modelin test tablosuna bakılarak önerilmişti. Burada uygulamadaki model (v3) doğrulama
setinin 715 görüntüsünde çalıştırılır; böylece eşiğin yalnız test setine uyup uymadığı görülür. Test satırları
karşılaştırma için ciktilar/test_olasiliklari_v3.npz dosyasından okunur. Ön işleme web demosuyla aynı.
Çıktı: ciktilar/esik_dogrulama_v3.json

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\esik_dogrulama.py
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
ESIKLER = (0.4, 0.5, 0.6, 0.7, 0.8)

satirlar = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "val"]
model = Interpreter(model_path=str(KOK / "web" / "model" / "model_float16.tflite"), num_threads=4)
model.allocate_tensors()
gi, ci = model.get_input_details()[0]["index"], model.get_output_details()[0]["index"]


def hazirla(yol):
    r = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    k = min(r.size)
    x, y = (r.width - k) // 2, (r.height - k) // 2
    return np.asarray(r.crop((x, y, x + k, y + k)).resize((224, 224), Image.BILINEAR, reducing_gap=None), np.float32)[None]


def tablo(P, y):
    dogru, guven = P.argmax(1) == y, P.max(1)
    return {"n": int(len(y)), "dogruluk": round(float(dogru.mean()), 4), "esigi_gecip_yanilan_0_6": int(((guven >= 0.6) & ~dogru).sum()),
            "dogrularin_ortanca_guveni": round(float(np.median(guven[dogru])), 3), "yanlislarin_ortanca_guveni": round(float(np.median(guven[~dogru])), 3), "esikler": [
        {"esik": e, "kapsam": round(float((guven >= e).mean()), 4), "ustundekilerin_dogrulugu": round(float(dogru[guven >= e].mean()), 4),
         "altindakilerin_dogrulugu": round(float(dogru[guven < e].mean()), 4)} for e in ESIKLER]}


P = []
for s in satirlar:
    model.set_tensor(gi, hazirla(KOK / "data" / "realwaste" / "RealWaste" / s["dosya"]))
    model.invoke()
    P.append(model.get_tensor(ci)[0].copy())
test = np.load(KOK / "ciktilar" / "test_olasiliklari_v3.npz")
sonuc = {"model": "v3 (web/model)", "dogrulama": tablo(np.array(P), np.array([SINIF.index(s["sinif"]) for s in satirlar])),
         "test": tablo(test["olasilik"], test["gercek"])}
(KOK / "ciktilar" / "esik_dogrulama_v3.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
