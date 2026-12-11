# Atık Ayrıştırma: Bilgisayarla Görü final projesi

Giresun Üniversitesi Bilgisayar Mühendisliği, Bilgisayarla Görü dersi. Atığın fotoğrafından malzeme türünü (9 sınıf) bulan model, Android uygulaması ve web demosu.

- **Veri:** RealWaste (UCI), 4.752 fotoğraf, grup bazlı bölme (`ciktilar/splits.csv`). Lisans CC BY-NC-SA 4.0.
- **Model:** ConvNeXtTiny + EfficientNetV2B0 topluluğu, TFLite float16. Test doğruluğu %89,5, macro F1 0,900.

| Klasör | İçerik |
|---|---|
| `notebooks/` | Veri hazırlama, klasik yöntem (HOG + renk + SVM), derin öğrenme ve model karşılaştırması |
| `mobil/` | Expo / React Native Android uygulaması (model telefonun içinde, internetsiz) |
| `web/` | Streamlit web demosu (ana dosya `web/streamlit_app.py`) |
| `sunucu/` | FastAPI sunucusu (yedek) |
| `ciktilar/` | Bölme dosyası, ölçümler, grafikler |
| `tools/`, `veri_kontrol/` | Yardımcı betikler ve ilk veri denetimi |

Ayrıntılı durum ve kararlar: `PROJE_DURUMU.md`.
