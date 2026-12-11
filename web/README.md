# Atık Ayrıştırma: web demosu

Bilgisayarla Görü dersi projesi (Giresun Üniversitesi Bilgisayar Mühendisliği). Atığın fotoğrafından malzeme türünü (9 sınıf) ve atılacağı Sıfır Atık kutusunu bulur.

- **Model:** ConvNeXtTiny + EfficientNetV2B0 topluluğu, TFLite float16 (68 MB). Test doğruluğu %89,5, macro F1 0,900 (714 test görüntüsü).
- **Veri:** RealWaste (UCI Machine Learning Repository), 4.752 fotoğraf, grup bazlı bölme. Lisans CC BY-NC-SA 4.0.
- **Android uygulaması:** aynı model telefonun içinde, internetsiz çalışır (ayrı APK).

## Yerelde çalıştırma

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Tarayıcısız test: `python test_web.py` (18 test görüntüsü, beklenen 17/18).

## Streamlit Community Cloud

Bu klasör bir GitHub deposunun kökü olarak yüklenir; ana dosya `streamlit_app.py`. Model dosyası 68 MB, GitHub'ın 100 MB sınırının altında.
