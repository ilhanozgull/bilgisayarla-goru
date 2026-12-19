# Atık Ayrıştırma

Atığın fotoğrafından malzeme türünü (9 sınıf) ve atılacağı geri dönüşüm kutusunu bulan bir görüntü sınıflandırma modeli, modeli telefonun içinde internetsiz çalıştıran Android uygulaması ve web sürümü.

BİLM-437 Bilgisayarlı Görü ve Görüntü Tanıma, final projesi · İlhan Özgül · Giresun Üniversitesi Bilgisayar Mühendisliği, Aralık 2026

- **Rapor:** [`rapor/rapor_depo.pdf`](rapor/rapor_depo.pdf) (52 sayfa; başında "soru → ölçüt → sayfa" haritası var)
- **Android uygulaması:** [APK 1.0.2](https://expo.dev/artifacts/eas/HN0ZHV-zL5YqaBN-5JTk0eo6SVJtlOrBPGQZLXDOjqk.apk) (115 MB)
- **Web sürümü:** https://atik-ayristirma.streamlit.app (12 saat ziyaret olmazsa uyur, ilk açılışta uyandırmak gerekir)

## Model ve sonuçlar

Uygulamadaki model (v3): ConvNeXtTiny + EfficientNetV2B0 topluluğu, TFLite float16, 68 MB.

| Test | Klasik temel (HOG + renk + SVM) | İlk topluluk | v3 (uygulamada) |
|---|---|---|---|
| RealWaste test seti (714 görüntü), doğruluk / macro F1 | 0,713 / 0,707 | 0,895 / 0,900 | 0,889 / 0,893 |
| Evde çekilen 47 yeni fotoğraf, doğruluk | – | 0,362 | 0,638 |

İlk topluluk yalnız RealWaste ile eğitildi ve ev fotoğraflarında zayıf kaldı (veri kayması); v3 ek veriyle yeniden eğitildi. Ev testi küçük (24 nesne, tek telefon), yön gösterir.

## Klasörler

| Klasör | İçerik |
|---|---|
| `notebooks/` | Çıktılarıyla birlikte altı defter: 01 veri hazırlama, 02 kalite ve klasik yöntem, 03 küçük CNN ve MobileNetV2, 04 beş ağın karşılaştırması, 05 ek veriyle eğitim (v2), 06 telefon ve ambalaj verisi (v3) |
| `ciktilar/` | Bölme dosyası (`splits.csv`), ölçümler, sonuç dosyaları (`sonuclar_*.json`), grafikler |
| `tools/` | Ölçüm ve grafik betikleri; her birinin başında ne yaptığı ve nasıl çalıştırıldığı yazıyor |
| `rapor/` | Raporun kaynağı (HTML) ve PDF'i; `bas.ps1` yeniden basar |
| `mobil/` | Expo / React Native Android uygulaması (model telefonun içinde) |
| `web/` | Streamlit web sürümü (`web/streamlit_app.py`) |
| `sunucu/` | FastAPI sunucusu; modeli bilgisayarda doğrulamak için kullanıldı |
| `veri_kontrol/` | İlk veri denetimi |

## Veri ve lisans

RealWaste (UCI, DOI 10.24432/C5SS4G): 4.752 fotoğraf, CC BY-NC-SA 4.0. Ek eğitim verisi: Garbage Dataset ve Recyclable and Household Waste (Kaggle, MIT), TACO (Zenodo, CC BY 4.0) ve kendi telefon fotoğraflarım. Ham veri depoda yok, defterler indirir. RealWaste'in lisansı nedeniyle model yalnız ticari olmayan kullanım içindir.
