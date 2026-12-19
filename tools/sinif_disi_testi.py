"""9 sınıfın dışında kalan nesnelerde uygulamadaki model (v3) ne diyor?

Uygulamada ayrı bir "bu atık değil" kontrolü yok; model her görüntüye 9 sınıftan birini verir, yalnız güven eşiği uyarır.
Görüntüler 13 Aralık denemesinin 9 sınıfa uymayan 7 karesi (ciktilar/telefon_denemesi_1.csv içinde gerçek sınıfı "—" olanlar).
Çıktı: ciktilar/sinif_disi_testi.json

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\sinif_disi_testi.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

KOK = Path(__file__).resolve().parent.parent
BILGI = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
TR, ESIK = [s["tr"] for s in BILGI["siniflar"]], BILGI["onerilen_guven_esigi"]
model = Interpreter(model_path=str(KOK / "web" / "model" / "model_float16.tflite"), num_threads=4)
model.allocate_tensors()
gi, ci = model.get_input_details()[0]["index"], model.get_output_details()[0]["index"]

nesneler = []
for r in csv.DictReader(open(KOK / "ciktilar" / "telefon_denemesi_1.csv", encoding="utf-8")):
    if r["gercek"] != "—":
        continue
    g = Image.open(KOK / "data" / "telefon_ilk_deneme" / "kesik" / f"{int(r['no']):02d}.png").convert("RGB")
    k = min(g.size)
    x, y = (g.width - k) // 2, (g.height - k) // 2
    model.set_tensor(gi, np.asarray(g.crop((x, y, x + k, y + k)).resize((224, 224), Image.BILINEAR, reducing_gap=None), np.float32)[None])
    model.invoke()
    p = model.get_tensor(ci)[0]
    nesneler.append({"no": int(r["no"]), "nesne": r["nesne"], "tahmin": TR[int(p.argmax())], "guven": round(float(p.max()), 3),
                     "emin": bool(p.max() >= ESIK)})
sonuc = {"model": "v3 (web/model)", "esik": ESIK, "n": len(nesneler), "emin_degil": sum(not n["emin"] for n in nesneler),
         "emin": sum(n["emin"] for n in nesneler), "nesneler": nesneler}
(KOK / "ciktilar" / "sinif_disi_testi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
