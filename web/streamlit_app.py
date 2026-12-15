"""Atık Ayrıştırma: web demosu (Streamlit).

Telefondaki uygulamayla aynı model: ConvNeXtTiny + EfficientNetV2B0 topluluğu, v3 (TFLite float16).
Ön işleme sunucudakiyle aynı (sunucu/app.py): EXIF yönü, ortadan kare kırpma, 224x224 bilinear,
0-255 float32. Bu yöntem 714 test görüntüsünde %88,7 doğruluk verdi (v3; Colab 0,889).

Yerelde: streamlit run streamlit_app.py
"""

import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # TensorFlow kuruluysa onun yorumlayıcısı
    from tensorflow.lite import Interpreter

MODEL_DIR = Path(__file__).parent / "model"
GORUNTU = 224
BILGI = json.loads((MODEL_DIR / "model_bilgisi.json").read_text(encoding="utf-8"))
SINIFLAR = BILGI["siniflar"]
ESIK = float(BILGI["onerilen_guven_esigi"])
KUTU_RENK = {"Mavi": "#1E63B5", "Sarı": "#E0B000", "Yeşil": "#2E8B3E", "Gri": "#8A8F96",
             "Kahverengi": "#7A4E2D", "Pembe": "#D65A93", "Koyu gri": "#3F444A"}
IPUCU = {
    "Cardboard": "Koli ve karton ambalajlar düzleştirilip mavi kutuya.",
    "Food Organics": "Yemek artıkları organik atık kutusuna.",
    "Glass": "Şişe ve kavanozlar kapağı çıkarılıp yeşil kutuya.",
    "Metal": "Kutu, konserve ve teneke gri kutuya.",
    "Miscellaneous Trash": "Geri dönüşmeyen karışık atıklar çöp kutusuna.",
    "Paper": "Gazete, dergi ve kağıtlar mavi kutuya.",
    "Plastic": "Pet şişe ve plastik ambalajlar sarı kutuya.",
    "Textile Trash": "Kıyafet ve kumaşlar tekstil kutusuna.",
    "Vegetation": "Yaprak, çim ve dallar organik atık kutusuna.",
}


@st.cache_resource(show_spinner="Model yükleniyor (68 MB)…")
def model_yukle():
    yorumlayici = Interpreter(model_path=str(MODEL_DIR / "model_float16.tflite"), num_threads=2)
    yorumlayici.allocate_tensors()
    return yorumlayici, threading.Lock()  # yorumlayıcı aynı anda tek istek işler


def on_isle(veri: bytes) -> tuple[np.ndarray, Image.Image]:
    """Fotoğrafı modelin girdisine (1, 224, 224, 3) çevirir; kırpılmış kareyi de döndürür."""
    resim = ImageOps.exif_transpose(Image.open(io.BytesIO(veri))).convert("RGB")
    g, y = resim.size
    kenar = min(g, y)
    kare = resim.crop(((g - kenar) // 2, (y - kenar) // 2, (g - kenar) // 2 + kenar, (y - kenar) // 2 + kenar))
    kucuk = kare.resize((GORUNTU, GORUNTU), Image.BILINEAR, reducing_gap=None)
    return np.asarray(kucuk, dtype=np.uint8).astype(np.float32)[None], kare


def tahmin_et(veri: bytes) -> dict:
    yorumlayici, kilit = model_yukle()
    t0 = time.perf_counter()
    x, kare = on_isle(veri)
    t1 = time.perf_counter()
    with kilit:
        yorumlayici.set_tensor(yorumlayici.get_input_details()[0]["index"], x)
        yorumlayici.invoke()
        p = yorumlayici.get_tensor(yorumlayici.get_output_details()[0]["index"])[0].copy()
    t2 = time.perf_counter()
    return {"p": p, "sira": np.argsort(-p), "kare": kare,
            "hazirlama_ms": 1000 * (t1 - t0), "model_ms": 1000 * (t2 - t1)}


def rozet(sinif: dict) -> str:
    renk = KUTU_RENK.get(sinif["kutu"], "#666")
    return (f'<span style="background:{renk};color:#fff;padding:6px 14px;border-radius:999px;'
            f'font-weight:700;font-size:0.95rem;">🗑 {sinif["kutu"]} kutu</span>')


def cubuk(p: float, renk: str) -> str:
    return (f'<div style="background:#E7ECE5;border-radius:6px;height:10px;flex:1;">'
            f'<div style="width:{max(1.0, p * 100):.1f}%;background:{renk};height:10px;border-radius:6px;"></div></div>')


# ---------------- Sayfa ----------------
st.set_page_config(page_title="Atık Ayrıştırma", page_icon="♻️", layout="centered")
st.title("♻️ Atık Ayrıştırma")
st.markdown("Atığın fotoğrafını çek ya da yükle; model türünü ve **hangi kutuya** atılacağını söylesin.")

# Canlı kamera yalnız seçilince açılır (sayfa açılır açılmaz kamera izni istenmesin).
# Telefonda "Fotoğraf yükle" düğmesi arka kamerayı tam çözünürlükte de açabilir.
YUKLE, CANLI = "🖼️ Fotoğraf yükle / çek", "🎥 Canlı kamera"
kaynak = st.segmented_control("Fotoğraf kaynağı", [YUKLE, CANLI], default=YUKLE, key="kaynak",
                              label_visibility="collapsed")
if kaynak == CANLI:
    girdi = st.camera_input("Nesneyi tek başına ve yakından çekin", key="kamera")
else:
    girdi = st.file_uploader("Telefonda bu düğme kamerayı da açar (Fotoğraf Çek).",
                             type=["jpg", "jpeg", "png", "webp"], key="dosya")

if girdi is None:
    st.info("Model 9 atık türünü tanır: karton, kağıt, plastik, cam, metal, yemek atığı, bitki, tekstil ve "
            "diğer çöp. En iyi sonuç için nesneyi tek başına, iyi ışıkta ve sade bir zeminde çekin.")
else:
    try:
        sonuc = tahmin_et(girdi.getvalue())
    except (UnidentifiedImageError, OSError):
        st.error("Dosya bir fotoğraf olarak okunamadı. JPEG ya da PNG yükleyin.")
        st.stop()

    p, sira = sonuc["p"], sonuc["sira"]
    ilk = SINIFLAR[int(sira[0])]
    guven = float(p[sira[0]])
    sol, sag = st.columns([1, 1], gap="large")
    with sol:
        st.image(sonuc["kare"], caption="Modelin gördüğü kare", width="stretch")
    with sag:
        if guven >= ESIK:
            st.caption("TAHMİN")
            st.markdown(f"<div style='font-size:2.2rem;font-weight:800;line-height:1.1'>{ilk['tr']}</div>",
                        unsafe_allow_html=True)
            st.markdown(rozet(ilk), unsafe_allow_html=True)
            st.write("")
            st.write(IPUCU.get(ilk["ad"], ""))
        else:
            st.warning(f"**Emin değilim.** En yakın tahmin {ilk['tr']} (%{guven * 100:.0f}), ama güven "
                       f"%{ESIK * 100:.0f} eşiğinin altında. Nesneyi tek başına, yakından ve iyi ışıkta tekrar çekin.")
        st.progress(min(1.0, guven), text=f"Güven: %{guven * 100:.0f}  (eşik %{ESIK * 100:.0f})")

    st.subheader("Diğer olasılıklar")
    for i in sira[:3]:
        s = SINIFLAR[int(i)]
        renk = KUTU_RENK.get(s["kutu"], "#666")
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:12px;margin:6px 0'>"
            f"<span style='width:10px;height:10px;border-radius:5px;background:{renk};display:inline-block'></span>"
            f"<span style='width:110px;font-weight:600'>{s['tr']}</span>{cubuk(float(p[i]), renk)}"
            f"<span style='width:48px;text-align:right;font-weight:700'>%{p[i] * 100:.0f}</span></div>",
            unsafe_allow_html=True)
    st.caption(f"Hazırlama {sonuc['hazirlama_ms']:.0f} ms · Model {sonuc['model_ms']:.0f} ms · sunucu işlemcisinde")

with st.expander("Model ve yöntem hakkında"):
    st.markdown(f"""
- **Model:** ConvNeXtTiny + EfficientNetV2B0 topluluğu (iki ağın olasılık ortalaması), TFLite float16, 68 MB.
- **Test sonucu:** doğruluk %{BILGI['test']['dogruluk'] * 100:.1f}, macro F1 {BILGI['test']['macro_f1']:.3f} (714 test görüntüsü, eğitimde hiç kullanılmadı).
- **Seçim:** 5 model (MobileNetV2, MobileNetV3, EfficientNetV2B0, DenseNet121, ConvNeXtTiny) ve hibritler aynı koşullarda yarıştı; kazanan doğrulama setine göre seçildi. Sonra bu topluluk ek veriyle yeniden eğitildi (v3).
- **Neden yeniden eğitildi:** yalnız RealWaste'le eğitilen model evde çekilen fotoğraflarda zayıftı. Ek veriyle eğitilen v3, eğitimde kullanılmayan 47 ev fotoğrafında doğruluğu %36'dan %64'e çıkardı (küçük bir test, yön gösterir).
- **Ön işleme:** fotoğraf ortadan kare kırpılır, 224×224'e küçültülür; normalizasyon modelin içindedir.
- **Güven eşiği %{ESIK * 100:.0f}:** test setinde eşiğin üstünde kalan tahmin oranı %{BILGI['guven_esigi_0_6']['kapsam'] * 100:.0f}, bunların doğruluğu %{BILGI['guven_esigi_0_6']['ustundekilerin_dogrulugu'] * 100:.0f}.
- **Veri seti:** RealWaste (UCI Machine Learning Repository), 4.752 fotoğraf, 9 sınıf, lisans CC BY-NC-SA 4.0. Ek eğitim verisi: Garbage Dataset ve Recyclable and Household Waste (Kaggle, MIT), TACO (CC BY 4.0), telefonla çekilen fotoğraflar.
- **Android uygulaması:** aynı model telefonun içinde, internetsiz çalışır.
""")
st.caption("Bilgisayarla Görü dersi projesi · Giresun Üniversitesi Bilgisayar Mühendisliği")
