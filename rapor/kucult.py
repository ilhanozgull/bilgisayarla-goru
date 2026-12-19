"""Basılan PDF'in içindeki büyük fotoğrafları JPEG'e çevirip dosyayı küçültür.

Edge bütün şekilleri kayıpsız gömüyor; fotoğraflı paftalar dosyayı 20 MB'ın üstüne çıkarıyordu. Yalnız 400 KB'tan büyük
görseller (fotoğraflar) JPEG yapılır, grafikler kayıpsız kalır. bas.ps1 basımdan sonra bunu çağırır.

Çalıştırma: .venv\\Scripts\\python.exe rapor\\kucult.py [rapor.pdf]
"""

import io
import os
import sys
from pathlib import Path

import pymupdf
from PIL import Image

PDF = Path(__file__).with_name(sys.argv[1] if len(sys.argv) > 1 else "rapor.pdf")
ESIK_BAYT, HEDEF_DPI, KALITE = 400_000, 260, 90

once = PDF.stat().st_size
d = pymupdf.open(PDF)
islenen = set()
for sayfa in d:
    for g in sayfa.get_image_info(xrefs=True):
        x = g["xref"]
        if not x or x in islenen or len(d.xref_stream_raw(x)) < ESIK_BAYT:
            continue
        islenen.add(x)
        pm = pymupdf.Pixmap(d, x)
        if pm.alpha or pm.colorspace.n != 3:
            pm = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(pm, 0) if pm.alpha else pm)
        im = Image.frombytes("RGB", (pm.width, pm.height), pm.samples)
        hedef = round((g["bbox"][2] - g["bbox"][0]) / 72 * HEDEF_DPI)
        if im.width > 1.1 * hedef:
            im = im.resize((hedef, round(im.height * hedef / im.width)), Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=KALITE, subsampling=0, optimize=True)
        sayfa.replace_image(x, stream=b.getvalue())
gecici = PDF.with_suffix(".kucuk.pdf")
d.save(gecici, garbage=4, deflate=True)
d.close()
os.replace(gecici, PDF)
print(f"{PDF.name}: {len(islenen)} fotoğraf küçültüldü: {once / 1e6:.1f} MB -> {PDF.stat().st_size / 1e6:.1f} MB")
