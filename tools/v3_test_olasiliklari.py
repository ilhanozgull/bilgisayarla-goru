"""Uygulamadaki modelin (web/model, şu an v3) RealWaste test setindeki 9 sınıf olasılıklarını çıkarır.

Ön işleme web demosuyla aynı: EXIF yönü, ortadan kare kırpma, 224x224 bilinear, 0-255 float32.
Çıktı: ciktilar/test_olasiliklari_v3.npz (dosya, gercek, olasilik). Şekiller tools/v3_sekiller.py ile çizilir.

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\v3_test_olasiliklari.py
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

satirlar = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "test"]
model = Interpreter(model_path=str(KOK / "web" / "model" / "model_float16.tflite"), num_threads=6)
model.allocate_tensors()
gi, ci = model.get_input_details()[0]["index"], model.get_output_details()[0]["index"]


def hazirla(yol):
    r = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    k = min(r.size)
    x, y = (r.width - k) // 2, (r.height - k) // 2
    return np.asarray(r.crop((x, y, x + k, y + k)).resize((224, 224), Image.BILINEAR, reducing_gap=None), np.float32)[None]


P = []
for i, s in enumerate(satirlar, 1):
    model.set_tensor(gi, hazirla(KOK / "data" / "realwaste" / "RealWaste" / s["dosya"]))
    model.invoke()
    P.append(model.get_tensor(ci)[0].copy())
    if i % 100 == 0:
        print(f"{i}/{len(satirlar)}")
P = np.array(P)
y = np.array([SINIF.index(s["sinif"]) for s in satirlar])
np.savez(KOK / "ciktilar" / "test_olasiliklari_v3.npz", dosya=np.array([s["dosya"] for s in satirlar]),
         gercek=y, olasilik=P, zemin=np.array([s["zemin"] for s in satirlar]))
print(f"Doğruluk: {(P.argmax(1) == y).mean():.4f}  ({len(y)} görüntü)")
