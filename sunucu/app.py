"""Atık sınıflandırma sunucusu (FastAPI + LiteRT).

Model: ConvNeXtTiny + EfficientNetV2B0 topluluğu (04 defteri), TFLite float16.
Giriş: telefondan gelen fotoğraf. Sunucu, eğitimdeki ön işlemeyi aynen uygular:
EXIF yönü düzeltilir, ortadan kare kırpılır, 224x224'e bilinear küçültülür,
0-255 RGB float32 olarak modele verilir (normalizasyon modelin içinde).

Çalıştırma (yerel):  .venv\\Scripts\\python.exe -m uvicorn app:app --port 8000
"""

import io
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # TensorFlow kuruluysa onun yorumlayıcısı da olur
    from tensorflow.lite import Interpreter

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
MODEL_DOSYA = os.environ.get("MODEL_DOSYA", "model_float16.tflite")
GORUNTU = 224
MAKS_BAYT = 15 * 1024 * 1024  # 15 MB

BILGI = json.loads((MODEL_DIR / "model_bilgisi.json").read_text(encoding="utf-8"))
SINIFLAR = BILGI["siniflar"]
ESIK = float(BILGI.get("onerilen_guven_esigi", 0.6))
etiketler = [s.strip() for s in (MODEL_DIR / "labels.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
assert etiketler == [s["ad"] for s in SINIFLAR], "labels.txt ile model_bilgisi.json sınıf sırası uyuşmuyor"

# Kutu renklerinin uygulamada gösterilecek hex karşılıkları (Sıfır Atık renkleri)
KUTU_RENK = {"Mavi": "#1E63B5", "Sarı": "#F2C200", "Yeşil": "#2E8B3E", "Gri": "#8A8F96",
             "Kahverengi": "#7A4E2D", "Pembe": "#E46FA4", "Koyu gri": "#3F444A"}

yorumlayici = Interpreter(model_path=str(MODEL_DIR / MODEL_DOSYA), num_threads=os.cpu_count() or 2)
yorumlayici.allocate_tensors()
GIRIS = yorumlayici.get_input_details()[0]
CIKIS = yorumlayici.get_output_details()[0]
assert tuple(GIRIS["shape"]) == (1, GORUNTU, GORUNTU, 3), GIRIS["shape"]
KILIT = threading.Lock()  # yorumlayıcı aynı anda tek istek işleyebilir

app = FastAPI(title="Atık Ayrıştırma API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def on_isle(veri: bytes) -> np.ndarray:
    """Fotoğrafı modelin beklediği (1, 224, 224, 3) float32 diziye çevirir."""
    try:
        resim = Image.open(io.BytesIO(veri))
        resim = ImageOps.exif_transpose(resim)  # telefon fotoğraflarının yönü
        resim = resim.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Dosya bir fotoğraf olarak okunamadı. JPEG ya da PNG gönderin.")
    g, y = resim.size
    kenar = min(g, y)  # eğitim görüntüleri kareydi: ortadan kare kırp
    sol, ust = (g - kenar) // 2, (y - kenar) // 2
    resim = resim.crop((sol, ust, sol + kenar, ust + kenar))
    resim = resim.resize((GORUNTU, GORUNTU), Image.BILINEAR, reducing_gap=None)
    return np.asarray(resim, dtype=np.uint8).astype(np.float32)[None]


def tahmin_et(x: np.ndarray) -> tuple[np.ndarray, float]:
    with KILIT:
        t0 = time.perf_counter()
        yorumlayici.set_tensor(GIRIS["index"], x)
        yorumlayici.invoke()
        p = yorumlayici.get_tensor(CIKIS["index"])[0].copy()
        return p, 1000 * (time.perf_counter() - t0)


def sinif_ozeti(i: int, p: float) -> dict:
    s = SINIFLAR[i]
    return {"sinif": s["ad"], "sinif_tr": s["tr"], "kutu": s["kutu"],
            "kutu_renk": KUTU_RENK.get(s["kutu"], "#666666"), "olasilik": round(float(p), 4)}


@app.get("/")
def kok():
    return {"servis": "Atık Ayrıştırma API", "model": BILGI["model"], "test_dogruluk": BILGI["test"]["dogruluk"],
            "guven_esigi": ESIK, "siniflar": SINIFLAR, "uc_noktalar": ["/saglik", "/tahmin (POST, alan: dosya)"]}


@app.get("/saglik")
def saglik():
    return {"durum": "hazır", "model": MODEL_DOSYA}


@app.post("/tahmin")
async def tahmin(dosya: UploadFile = File(...)):
    t0 = time.perf_counter()
    veri = await dosya.read()
    if not veri:
        raise HTTPException(status_code=400, detail="Boş dosya geldi.")
    if len(veri) > MAKS_BAYT:
        raise HTTPException(status_code=413, detail="Fotoğraf çok büyük (en fazla 15 MB).")
    x = on_isle(veri)
    p, model_ms = tahmin_et(x)
    sira = np.argsort(-p)
    en_iyi = sinif_ozeti(int(sira[0]), p[sira[0]])
    emin = bool(p[sira[0]] >= ESIK)
    return {
        **en_iyi,
        "emin": emin,
        "guven_esigi": ESIK,
        "mesaj": None if emin else "Model emin değil. Nesneyi tek başına, yakından ve iyi ışıkta tekrar çekin.",
        "ilk3": [sinif_ozeti(int(i), p[i]) for i in sira[:3]],
        "olasiliklar": {SINIFLAR[i]["ad"]: round(float(p[i]), 4) for i in range(len(SINIFLAR))},
        "sure_ms": {"model": round(model_ms, 1), "toplam": round(1000 * (time.perf_counter() - t0), 1)},
    }
