# Atık Ayrıştırma: web sürümü

Atığın fotoğrafından malzeme türünü (9 sınıf) ve atılacağı Sıfır Atık kutusunu bulur. BİLM-437 Bilgisayarlı Görü ve Görüntü Tanıma final projesinin parçası; iPhone'dan ve bilgisayardan denenebilmesi için hazırlandı.

- **Adres:** https://atik-ayristirma.streamlit.app
- **Model:** telefondaki uygulamayla aynı dosya (v3): ConvNeXtTiny + EfficientNetV2B0 topluluğu, TFLite float16 (68 MB). RealWaste test doğruluğu %88,9, macro F1 0,893 (714 görüntü).
- **Veri:** RealWaste (UCI), 4.752 fotoğraf, grup bazlı bölme, CC BY-NC-SA 4.0; ek eğitim verisi ana README'de.

## Yerelde çalıştırma

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Tarayıcısız test: `python test_web.py` (18 test görüntüsü, beklenen 17/18; görüntüler `data/realwaste` klasöründen okunur).

## Yayın

Streamlit Community Cloud bu depoyu kullanır: dal `main`, ana dosya `web/streamlit_app.py`. Tema ayarı depo kökündeki `.streamlit/config.toml` dosyasından okunur.
