"""Uygulama simgelerini üretir: yeşil zemin üzerinde üç oklu geri dönüşüm halkası.

Çıktılar mobil/assets/ altına yazılır (Expo şablonunun dosya adları ve boyutlarıyla):
  icon.png (1024, RGB), android-icon-foreground.png (512, saydam), android-icon-background.png (512),
  android-icon-monochrome.png (432, beyaz), favicon.png (48), splash-icon.png (1024, saydam)

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\ikon_uret.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "mobil" / "assets"
YESIL = (31, 111, 67, 255)  # tema: RENK.ana #1F6F43
BEYAZ = (255, 255, 255, 255)
OLCEK = 4  # kenar yumuşatma için büyük çizip küçültüyoruz


def halka(boyut: int, renk, kapsam: float) -> Image.Image:
    """Saydam zemine üç oklu halka çizer. kapsam: simgenin kenara oranı (0-1)."""
    n = boyut * OLCEK
    resim = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ciz = ImageDraw.Draw(resim)
    merkez = n / 2
    yaricap = n * kapsam / 2 * 0.78
    kalinlik = n * kapsam * 0.13
    for k in range(3):
        bas = -90 + k * 120 + 14  # her ok 120 derecelik dilimde, aralarda boşluk
        son = bas + 120 - 46
        kutu = [merkez - yaricap, merkez - yaricap, merkez + yaricap, merkez + yaricap]
        ciz.arc(kutu, bas, son, fill=renk, width=int(kalinlik))
        # okun ucu: yayın bittiği yerde, saat yönünü gösteren üçgen
        a = math.radians(son)
        orta = yaricap - kalinlik / 2  # PIL yay kalınlığını kutunun içine doğru çizer
        uc_merkez = (merkez + orta * math.cos(a), merkez + orta * math.sin(a))
        teget = (-math.sin(a), math.cos(a))  # saat yönü
        dik = (math.cos(a), math.sin(a))
        boy, en = kalinlik * 1.25, kalinlik * 1.05
        ileri = (uc_merkez[0] + teget[0] * boy, uc_merkez[1] + teget[1] * boy)
        sol = (uc_merkez[0] + dik[0] * en, uc_merkez[1] + dik[1] * en)
        sag = (uc_merkez[0] - dik[0] * en, uc_merkez[1] - dik[1] * en)
        ciz.polygon([ileri, sol, sag], fill=renk)
    return resim.resize((boyut, boyut), Image.LANCZOS)


def zemin(boyut: int, renk, kose: float = 0.0) -> Image.Image:
    n = boyut * OLCEK
    resim = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(resim).rounded_rectangle([0, 0, n - 1, n - 1], radius=int(n * kose), fill=renk)
    return resim.resize((boyut, boyut), Image.LANCZOS)


# iOS/genel simge: düz yeşil kare + beyaz halka (sistem köşeleri kendisi yuvarlar)
ikon = Image.new("RGBA", (1024, 1024), YESIL)
ikon.alpha_composite(halka(1024, BEYAZ, 0.72))
ikon.convert("RGB").save(CIKTI / "icon.png")

# Android uyarlanabilir simge: ön plan güvenli bölgede (ortadaki ~%66)
halka(512, BEYAZ, 0.50).save(CIKTI / "android-icon-foreground.png")
Image.new("RGBA", (512, 512), YESIL).save(CIKTI / "android-icon-background.png")
halka(432, BEYAZ, 0.50).save(CIKTI / "android-icon-monochrome.png")

# Web simgesi ve açılış ekranı simgesi
fav = zemin(48, YESIL, 0.22)
fav.alpha_composite(halka(48, BEYAZ, 0.80))
fav.save(CIKTI / "favicon.png")
halka(1024, YESIL, 0.55).save(CIKTI / "splash-icon.png")
print("Simgeler yazıldı:", sorted(p.name for p in CIKTI.glob("*.png")))
