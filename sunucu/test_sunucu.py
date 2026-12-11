"""Sunucuyu test setinin tamamıyla dener ve Colab'daki sonuçla karşılaştırır.

Fotoğraflar gerçek bir HTTP isteği gibi /tahmin'e gönderilir (FastAPI TestClient).
Beklenen: doğruluk ~0,895 (04 defterindeki topluluk test sonucu). Büyük fark,
sunucudaki ön işlemenin eğitimdekinden farklı olduğunu gösterir.

Çalıştırma:  .venv\\Scripts\\python.exe test_sunucu.py [--adet 714]
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

from fastapi.testclient import TestClient

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from app import app  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adet", type=int, default=0, help="0: test setinin tamamı")
arg = ap.parse_args()

satirlar = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "test"]
if arg.adet:
    satirlar = satirlar[: arg.adet]
veri_dir = KOK / "data" / "realwaste" / "RealWaste"

istemci = TestClient(app)
assert istemci.get("/saglik").json()["durum"] == "hazır"

# Hatalı girdiler düzgün mesaj vermeli
r = istemci.post("/tahmin", files={"dosya": ("bos.jpg", b"", "image/jpeg")})
assert r.status_code == 400, r.text
r = istemci.post("/tahmin", files={"dosya": ("metin.jpg", b"bu bir resim degil", "image/jpeg")})
assert r.status_code == 400, r.text
print("Hata durumları: tamam (boş dosya ve resim olmayan dosya 400 döndü)")

dogru, emin_say, emin_dogru, sureler = 0, 0, 0, []
for i, s in enumerate(satirlar, 1):
    yol = veri_dir / s["dosya"]
    r = istemci.post("/tahmin", files={"dosya": (yol.name, yol.read_bytes(), "image/jpeg")})
    r.raise_for_status()
    j = r.json()
    ok = j["sinif"] == s["sinif"]
    dogru += ok
    if j["emin"]:
        emin_say += 1
        emin_dogru += ok
    sureler.append(j["sure_ms"]["toplam"])
    if i % 100 == 0:
        print(f"{i}/{len(satirlar)}  doğruluk şimdilik {dogru / i:.3f}")

n = len(satirlar)
print(f"\nTest görüntüsü: {n}")
print(f"Doğruluk: {dogru / n:.4f}   (Colab'da topluluk: 0.8950)")
print(f"Emin olunan tahmin oranı: {emin_say / n:.3f}, bunların doğruluğu: {emin_dogru / max(emin_say, 1):.3f}"
      f"   (Colab: 0.910 ve 0.931)")
print(f"Sunucu süresi (ön işleme + model), ortanca: {statistics.median(sureler):.0f} ms")
