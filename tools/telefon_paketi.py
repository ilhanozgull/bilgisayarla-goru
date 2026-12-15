"""data/telefon fotoğraflarını 06 defterinin okuyacağı küçük bir zip'e çevirir (data/telefon_egitim.zip).

Her fotoğraf uygulamadaki gibi ortadan kare kırpılır, 448x448'e küçültülür. Üstveri (EXIF) yazılmaz.
Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\telefon_paketi.py
"""

import csv
import io
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parent.parent
KLASOR = {"karton": "Cardboard", "yemek": "Food Organics", "cam": "Glass", "metal": "Metal", "diger": "Miscellaneous Trash",
          "kagit": "Paper", "plastik": "Plastic", "tekstil": "Textile Trash", "bitki": "Vegetation"}
etiket = list(csv.DictReader(open(KOK / "ciktilar" / "telefon_etiketleri.csv", encoding="utf-8")))
hedef = KOK / "data" / "telefon_egitim.zip"
with zipfile.ZipFile(hedef, "w", zipfile.ZIP_STORED) as z:
    satir = io.StringIO()
    w = csv.writer(satir, lineterminator="\n")
    w.writerow(["dosya", "sinif", "nesne"])
    for e in etiket:
        r = ImageOps.exif_transpose(Image.open(KOK / "data" / "telefon" / e["dosya"])).convert("RGB")
        k = min(r.size)
        x, y = (r.width - k) // 2, (r.height - k) // 2
        b = io.BytesIO()
        r.crop((x, y, x + k, y + k)).resize((448, 448), Image.LANCZOS).save(b, "JPEG", quality=92)
        ad = e["dosya"].replace(".jpeg", ".jpg")
        z.writestr(ad, b.getvalue())
        w.writerow([ad, KLASOR[e["sinif"]], e["nesne"]])
    z.writestr("etiketler.csv", satir.getvalue())
print(f"{hedef.name}: {len(etiket)} fotoğraf, {hedef.stat().st_size / 1e6:.1f} MB")
