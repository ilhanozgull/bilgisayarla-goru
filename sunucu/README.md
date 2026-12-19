---
title: Atik Ayristirma API
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Atık Ayrıştırma API

BİLM-437 Bilgisayarlı Görü ve Görüntü Tanıma final projesi (Giresun Üniversitesi). Atığın fotoğrafından malzeme türünü (9 sınıf) ve atılacağı geri dönüşüm kutusunu bulur.

- **Model:** ConvNeXtTiny + EfficientNetV2B0 topluluğu, TFLite float16 (68 MB). Uygulamadaki dosyayla aynı (v3). RealWaste test doğruluğu %88,9, macro F1 0,893.
- **Veri:** RealWaste (4.752 görüntü, 9 sınıf), grup bazlı bölme. CC BY-NC-SA 4.0.
- **Uç noktalar:**
  - `GET /saglik`: sunucu hazır mı
  - `POST /tahmin`: `dosya` alanında fotoğraf (multipart). Döner: sınıf, Türkçe adı, kutu rengi, güven, `emin` (güven ≥ 0,6), ilk 3 tahmin, süre.
  - `GET /docs`: deneme sayfası

## Yerelde çalıştırma

```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Test setiyle doğrulama: `.venv\Scripts\python.exe test_sunucu.py`
