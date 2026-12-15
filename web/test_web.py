"""Web demosunu tarayıcı açmadan sınar (Streamlit AppTest).

1) Boş sayfa hatasız açılıyor mu?
2) Bozuk dosyada anlaşılır hata veriyor mu?
3) Kamera girişi çalışıyor mu?
4) Test bölümünden 18 görüntünün (her sınıftan 2, tohum 42 ile seçilmişti) hepsi dosya yüklemeyle sınıflandırılıyor mu?

Görüntüler data/realwaste klasöründen okunur (git'e girmez, 01 defteri indirir).
Çalıştırma (DersProje klasöründen): sunucu\\.venv\\Scripts\\python.exe web\\test_web.py
"""

import json
import re
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

KOK = Path(__file__).resolve().parent
UYGULAMA = str(KOK / "streamlit_app.py")
VERI_DIR = KOK.parent / "data" / "realwaste" / "RealWaste"
ORNEKLER = {
    "Cardboard": (83, 29), "Food Organics": (307, 141), "Glass": (129, 115), "Metal": (136, 642),
    "Miscellaneous Trash": (120, 455), "Paper": (89, 373), "Plastic": (40, 39),
    "Textile Trash": (16, 83), "Vegetation": (172, 415),
}
BILGI = json.loads((KOK / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
TR = {s["ad"]: s["tr"] for s in BILGI["siniflar"]}


def yeni():
    at = AppTest.from_file(UYGULAMA, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def sayfa_metni(at) -> str:
    parcalar = [m.value for m in at.markdown] + [w.value for w in at.warning] + [e.value for e in at.error]
    parcalar += [p.proto.text for p in at.get("progress")]
    return "\n".join(str(p) for p in parcalar)


# 1) Boş sayfa
at = yeni()
assert any("9 atık türünü" in i.value for i in at.info), "Boş sayfa bilgisi yok"
print("1) Boş sayfa: tamam")

# 2) Bozuk dosya
at.file_uploader(key="dosya").upload("bozuk.jpg", b"bu bir resim degil", "image/jpeg").run()
assert not at.exception, at.exception
assert any("okunamadı" in e.value for e in at.error), "Bozuk dosya hatası görünmedi"
print("2) Bozuk dosya: anlaşılır hata gösterildi")

# 3) Kamera girişi
at = yeni()
assert not at.get("camera_input"), "Canlı kamera seçilmeden açılmamalı"
at.segmented_control(key="kaynak").set_value("🎥 Canlı kamera").run()
cam = (VERI_DIR / "Glass" / "Glass_115.jpg").read_bytes()
at.camera_input(key="kamera").upload("kamera.jpg", cam, "image/jpeg").run()
assert not at.exception, at.exception
metin = sayfa_metni(at)
assert "Cam" in metin, "Kamera fotoğrafı için sonuç görünmedi"
print("3) Kamera girişi: Cam fotoğrafı -> sonuç gösterildi")

# 4) 18 test görüntüsü
ogeler = [(f"{sinif}_{no}.jpg", sinif) for sinif, nolar in ORNEKLER.items() for no in nolar]
dogru = 0
for ad, sinif in ogeler:
    at = yeni()
    at.file_uploader(key="dosya").upload(ad, (VERI_DIR / sinif / ad).read_bytes(), "image/jpeg").run()
    assert not at.exception, (ad, at.exception)
    metin = sayfa_metni(at)
    # Emin olunan tahminde sınıf adı büyük yazıyla, emin değilse uyarıda "En yakın tahmin X" olarak geçer
    m = re.search(r"font-weight:800;line-height:1.1'>([^<]+)<", metin) or re.search(r"En yakın tahmin (.+?) \(", metin)
    tahmin = m.group(1) if m else "?"
    tamam = tahmin == TR[sinif]
    dogru += tamam
    print(f"   {ad:30s} gerçek {TR[sinif]:12s} tahmin {tahmin:12s} {'✓' if tamam else '✗'}")
print(f"4) 18 test görüntüsü: {dogru}/{len(ogeler)} doğru")
sys.exit(0 if dogru >= 16 else 1)
