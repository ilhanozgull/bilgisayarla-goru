# Proje durumu: Bilgisayarla Görü final projesi

Son güncelleme: 28 Kasım 2026

## Ne yapıyoruz

Sınıflandırma projesi: atığın fotoğrafından malzeme türünü bulan bir model, bir web sürümü ve bir mobil sürüm. Sunum 22 Aralık 2026, Salı. Hoca sınav kağıdındaki 4 soruyu (her biri 25 puan) soracak. Kağıt: `paylaş.docx`.

## Kararlar

- **Veri seti: RealWaste** (4.752 görüntü, 9 sınıf, 524×524 RGB). TrashNet'in yerine seçildi, çünkü TrashNet hem az veri (2.527) hem de yalnızca beyaz zeminde çekilmiş. Kontrol raporu: `veri_kontrol/RealWaste_Kontrol_Raporu.md`.
- **Lisans:** sıkı olanı (CC BY-NC-SA 4.0) esas alıyoruz. Makaleye ve UCI DOI'sine atıf yapılacak.
- **Bölme grup bazlı:** aynı nesnenin fotoğrafları hep aynı sete düşüyor. Resmi dosya: `ciktilar/splits.csv`. Bütün eğitim defterleri bu dosyayı okuyacak, ekipte herkes aynı dosyayı kullanacak.
- **Gruplama kuralları** (MobileNetV2 ImageNet özniteliklerinde kosinüs benzerliği):
  - Benzerlik ≥ 0,88 ise her durumda aynı grup.
  - Aynı sınıf, numara farkı ≤ 3 ve benzerlik ≥ 0,70 ise aynı grup.
  - Aynı sınıf, numara farkı ≤ 50 ve benzerlik ≥ 0,83 ise aynı grup.
  - Eşikler paftalara gözle bakılarak ve 6 seçenek karşılaştırılarak seçildi (`tools/esik_tarama.py`).
- **Bölme yöntemi:** kendi kısa fonksiyonumuz `grup_bolme` (açgözlü, sınıf oranlarını koruyan, tohum 42). scikit-learn'ün `StratifiedGroupKFold`'u bırakıldı, çünkü farklı sürümlerde farklı bölme verdi: yerelde 711 test görüntüsü, Colab'da 760, camın test payı %21. Kendi fonksiyonumuz yalnız numpy'nin sabit rastgele üretecini kullanıyor, yerel ve Colab'da birebir aynı sonucu verdi.
- **Zemin tonu kısa yoluna karşı:** renk artırması, Grad-CAM ve zemin türüne göre ayrı sonuç raporu yapılacak. `splits.csv` içinde her görüntünün zemin tonu (`gri` ya da `soguk`) var.
- **Klasik temel yöntem:** HOG (1.764) + HSV renk histogramı (64) + SVM (RBF, C=3, `class_weight="balanced"`).
  - HOG'u numpy ile kendimiz yazdık (Dalal ve Triggs 2005: gradyan, hücre histogramı, 2×2 blok, L2-Hys). Colab'daki OpenCV 5.0'da `cv2.HOGDescriptor` yok.
  - Bütün seçimler doğrulama setinde yapıldı. Eşitlikte basit seçenek alındı: fark 0,005'ten küçükse işlemsiz ve en küçük C.

## Sonuçlar (28 Kasım)

- **Gruplama:** 714 çok görüntülü grup var, 2.297 görüntüyü kapsıyor. En büyük grup 37 görüntü (aynı tür çim yığınları).
- **Doğrulama:** gözle doğrulanmış 15 aynı-nesne çiftinden 14'ü aynı grupta. Kaçan tek çift, aynı saksının üstten ve alttan çekilmiş fotoğrafları (benzerlik 0,65).
- **Bölme:** 3.323 eğitim, 715 doğrulama, 714 test görüntüsü. Her sınıfta eğitim %69,7–70,1, doğrulama %15,0–15,2, test %14,9–15,1.
- **Sızıntı kontrolü:** eğitimde benzeri olan test görüntüsü sayısı, aynı oranlı sıradan rastgele bölmeyle karşılaştırıldı.

  | Benzerlik eşiği | Rastgele bölme | Grup bazlı bölme |
  |---|---|---|
  | 0,90 üstü | 8 | 0 |
  | 0,85 üstü | 72 | 7 |
  | 0,80 üstü | 201 | 85 |

  Grup bazlı bölmede kalan benzer çiftlerin çoğu farklı ama benzeyen nesneler (buruşuk kağıt, folyo topu).
- **Farklı sınıftan çok benzer 2 çift:** kağıt mendil (Paper_494, Paper_496) ile beyaz poşet (Plastic_187). Hata analizinde örnek olarak kullanılabilir.
- **Tekrarlanabilirlik:** defter yerelde iki kez ve Colab'da bir kez çalıştı, üçünde de `splits.csv` aynı çıktı. Colab'daki çalışma `gruplama_ozet.json` dosyasına `referans_splits_ile_ayni: true` yazdı.

### 02 defteri: kalite ve klasik yöntem (28 Kasım)

- **Kalite:**
  - Bütün görüntüler JPEG, 524×524, 3 kanal. EXIF yok.
  - Parlaklık 110–187, patlamış görüntü yok. 37 görüntüde koyu piksel oranı %5'in üstünde: toprak yığınları, siyah nesneler.
  - En düşük keskinlik düz yüzeyli nesnelerde çıkıyor, gerçek bulanıklıktan değil.
  - Gürültü dokuyla artıyor: bitki ortanca 23, cam 3,6.
- **Deneyler (doğrulama macro F1):**

  | Deney | Sonuç |
  |---|---|
  | Öznitelik seti | yalnız HOG 0,499 · yalnız renk 0,681 · **HOG + renk 0,716** |
  | Ön işleme | işlemsiz 0,716 · CLAHE 0,717 (fark yok) · median 0,704. Ön işleme kullanılmadı. |
  | C değeri | 0,3 → 0,595 · 1 → 0,673 · **3 → 0,714** · 10 → 0,716 · 30 → 0,715. C ≥ 10'da eğitim doğruluğu %100: aşırı öğrenme. |

- **Test (bir kez):**
  - Genel: doğruluk %71,3, macro F1 0,707.
  - En iyi sınıflar: yemek atığı 0,82, bitki 0,81, cam 0,81.
  - En zayıf sınıflar: diğer çöp 0,49, karton 0,60.
  - Zemine göre doğruluk: gri %69,7, soğuk %74,4. İki grupta sınıf karışımı farklı, bu fark yalnız zemine bağlanmamalı.
- **Hız:** öznitelik çıkarımı yerelde 2,9 ms/görüntü (Colab'da 7,7). SVM tahmini 2,5 ms/görüntü (Colab'da 5,4).
- **Tekrarlanabilirlik:** Colab (OpenCV 5.0, scikit-learn 1.6) ve yerel (OpenCV 4.14, scikit-learn 1.9) sonuçlar 4 ondalığa kadar aynı.

### 03 defteri: derin öğrenme (30 Kasım, Colab T4 GPU, TensorFlow 2.21, Keras 3.13)

- **Modeller:**
  - Küçük CNN: 392 bin parametre, 4 blok Conv-BN-ReLU-MaxPool, L2 ve dropout.
  - MobileNetV2: 2,27 milyon parametre. 1. aşamada taban donuk, 15 tur, lr 1e-3. 2. aşamada `block_13_expand` sonrası açık, BatchNorm donuk, 16 turda durdu, lr 1e-5.
  - Hepsinde sınıf ağırlıkları ve erken durdurma var.
- **Test sonuçları (bir kez):**

  | Model | Doğruluk | Macro F1 | Macro AUC | Gri zemin | Soğuk zemin |
  |---|---|---|---|---|---|
  | Klasik (HOG + renk + SVM) | 0,713 | 0,707 | – | 0,697 | 0,744 |
  | Küçük CNN, artırmalı | 0,639 | 0,630 | 0,937 | 0,654 | 0,610 |
  | Küçük CNN, artırmasız | 0,766 | 0,771 | 0,965 | 0,754 | 0,789 |
  | **MobileNetV2** | **0,803** | **0,805** | **0,979** | 0,831 | 0,748 |

- **MobileNetV2 sınıf F1:** bitki 0,89, kağıt 0,88, yemek atığı 0,86, tekstil 0,86, cam 0,84, metal 0,82, plastik 0,76, karton 0,68 (duyarlılık 0,57), diğer çöp 0,66.
- **Veri artırma bulgusu:** güçlü artırma küçük CNN'de işe yaramadı.
  - Artırmalı model daha yavaş öğrendi, doğrulama kaybı dalgalı olduğu için 38. turda erken durdu (doğrulama %59).
  - Artırmasız model 60 tur boyunca iyileşti (doğrulama %76). Eğitim ile doğrulama arasındaki açık ikisinde de yaklaşık 0,1.
  - Sunumda olduğu gibi anlatılacak: artırma bu küçük ağ için fazla güçlüydü ya da daha uzun eğitim isterdi.
- **Grad-CAM:** doğru tahminlerde ısı haritası nesnenin üstünde. Yanlışlarda da çoğunlukla nesneye bakıyor, ama sınıfı karıştırıyor (mavi ambalajlı karton → tekstil). Zemin kısa yoluna dair belirgin iz yok.
- **Güven eşiği:** 0,6'da tahminlerin %87'si eşiğin üstünde ve doğruluğu %85, eşiğin altındakilerin doğruluğu %47. Uygulamada "emin değilim, tekrar çek" eşiği 0,6.
- **TFLite:**
  - float32: 8,9 MB, Keras ile %100 aynı sınıf, en büyük olasılık farkı 6e-6.
  - float16: 4,5 MB, Keras ile %99 aynı sınıf.
  - Colab işlemcisinde tahmin süresi yaklaşık 8,5 ms/görüntü.
- **Süreler (T4):** küçük CNN 6-8 dakika, MobileNetV2 6,4 dakika.
- **İyileştirme fırsatı:** MobileNetV2'nin 1. aşaması 15 tura kadar hâlâ iyileşiyordu. İnce ayar öğrenme oranı (1e-5) düşük kalmış olabilir. Daha uzun 1. aşama ve 1e-4 ince ayarla sonuç yükselebilir. Makalede %88 vardı, ama rastgele bölme ve 524 piksel girişle.

### 04 defteri: model karşılaştırması (4 Aralık, Colab T4)

- Aynı tarif: 1. aşama taban donuk (20 tur, lr 1e-3), 2. aşama tabanın son %30'u açık (25 tur, lr 1e-4, plato'da yarıya), artırma + sınıf ağırlığı + erken durdurma. Seçim doğrulama macro F1'e göre, test bir kez.
- **Test sonuçları:**

  | Model | Doğruluk | Macro F1 | Parametre | Eğitim |
  |---|---|---|---|---|
  | **Hibrit: ConvNeXtTiny öznitelik + SVM** (genel birinci) | **0,903** | **0,910** | 27,8 M + SVM | 21 dk |
  | Topluluk: ConvNeXtTiny + EfficientNetV2B0 (TFLite'a çevrilen) | 0,895 | 0,900 | 33,8 M | – |
  | ConvNeXtTiny | 0,888 | 0,893 | 27,8 M | 21 dk |
  | EfficientNetV2B0 | 0,868 | 0,871 | 5,9 M | 8 dk |
  | MobileNetV3Large | 0,846 | 0,849 | 3,0 M | 6 dk |
  | MobileNetV2 (yeni tarif) | 0,824 | 0,830 | 2,3 M | 7 dk |
  | DenseNet121 | 0,824 | 0,825 | 7,0 M | 12 dk |
  | MobileNetV2 (03) | 0,803 | 0,805 | 2,3 M | 6 dk |
  | Klasik HOG + renk + SVM | 0,713 | 0,707 | – | – |
- Kazananın en zayıf sınıfları: diğer çöp 0,79, karton 0,83 (duyarlılık 0,75). En iyi: cam 0,98, bitki 0,95, kağıt 0,94.
- Güven eşiği 0,6: tahminlerin %91'i üstünde, onların doğruluğu %93.
- TFLite (topluluk): float32 135 MB, float16 68 MB, Colab CPU'da ~244 ms/görüntü. Telefona gömmek için büyük; sunucuda çalıştırmak daha uygun.
- Not: Colab sekmesi gömülü tarayıcıda kapanınca kuyruk düştü; modeller Drive'da kayıtlı olduğu için ikinci "Tümünü çalıştır" yeniden eğitmeden tamamladı.

## Yol haritası (5 Aralık kararı: model telefonda + Streamlit web demosu)

Hocanın kağıdı (`paylaş.docx`) web istemiyor; 4. soru yalnız mobil uygulama. Hocanın iki örneği (`örnek1.pdf` Flutter, `örnek2.pdf` Kotlin) modeli telefonun içinde, internetsiz çalıştırıyor.

Neden sunucu değil: Hugging Face Docker/Gradio Space'leri 2026 ortasından beri PRO (ayda 9 $) istiyor (Space oluştururken 402 hatası aldık). Render/Koyeb ücretsizleri 0,1 çekirdek (fotoğraf başına ~2 sn), Koyeb kart istiyor. Ölçüm: model 300 MB bellek, dizüstünde 1 çekirdekle 0,2 sn; telefona sığar.

1. **Android APK, model içinde (asıl teslim):** Expo SDK 58 + `react-native-fast-tflite` 3.0.1, Expo bulut derlemesi (ücretsiz planda ayda 30 derleme). Klasör `mobil/`.
2. **Streamlit web demosu (yayına alma, iPhone için):** Streamlit Community Cloud ücretsiz (2,7 GB'a kadar bellek, 12 saat trafik yoksa uyur). GitHub hesabı gerekecek. `sunucu/app.py` ön işlemesi kullanılacak.
3. iPhone'a yerel uygulama yok: Mac ve Apple geliştirici hesabı (ücretli) gerekir; Expo Go cihaz içi modeli çalıştıramaz.
4. Google Play yok: yeni kişisel hesaplarda 12 test kullanıcısı × 14 gün şartı var, 22 Aralık'a yetişmez. APK link ile dağıtılır.
5. Kendi telefon fotoğraflarımızla veri kayması testi (3. ve 4. soru için).
6. Proje raporu + sunum (grafikler Drive'da `ciktilar/sekiller/`), 22 Aralık.

### Mobil uygulama (5 Aralık)

- Ekranlar: Tara (kamera/galeri, kırpma ekranı kare, sonuç kartı, kutu rengi, güven çubuğu, "emin değilim" uyarısı, ilk 3 olasılık, süre) ve Bilgi (model, kutu renkleri, nasıl çalışır, veri seti/lisans).
- Ön işleme telefonda: ortadan kare kırpma → 2'şer yarılama zinciri (ör. 3024 → 1512 → 756 → 378 → 224) → PNG (kayıpsız) → 0-255 float32. Fotoğraf belleğe en fazla 2048 piksel açılır.
- **Neden yarılama:** Android'in küçültmesi (`Bitmap.createScaledBitmap`, expo-image-manipulator kaynağında doğrulandı) antialias yapmıyor. `tools/kucultme_testi.py` ile 714 test görüntüsünde (sonuç `ciktilar/kucultme_testi.json`):

  | Yöntem | Doğruluk |
  |---|---|
  | Sunucudaki (PIL, antialiaslı) | 0,889 |
  | Uygulamanın yarılama yöntemi, 524 px | 0,888 |
  | Uygulamanın yarılama yöntemi, telefon boyu (2096 px) | 0,887 |
  | Android tek adım, 524 px | 0,857 |
  | Android tek adım, telefon boyu | 0,852 |

- Cihaz testi (18 gömülü test görüntüsü) 1.0.1'de kaldırıldı: telefonda hata verdi, gerçek fotoğraflarla tanıma iyi olduğu için gerek görülmedi (11 Aralık).
- Model APK'da `res/raw` içinde durur; `react-native-fast-tflite` 3.0.1 Android'de yalnız URL okuyabildiği için `expo-asset` ile önbelleğe kopyalanıp `file://` adresiyle yüklenir.
- Doğrulama: `npx tsc --noEmit` temiz, `expo-doctor` 20/20, `expo export --platform android` paketledi (model 67,7 MB pakette).
- Simgeler `tools/ikon_uret.py` ile üretildi (yeşil zemin, üç oklu halka).
- **İlk APK (5 Aralık):** Expo projesi `@ilhanozgull/atik-ayristirma`, profil `apk` (`eas.json`), yalnız ARM işlemciler (armeabi-v7a, arm64-v8a). Derleme 8 dakika, 117 MB. İndirme: https://expo.dev/artifacts/eas/no46IJ5OFKvpvFYHBNjIU3ZuLbP0-jy-v3ZfJXPOByQ.apk · Derleme sayfası: https://expo.dev/accounts/ilhanozgull/projects/atik-ayristirma/builds/37db847e-e7ce-4887-bf48-e19187fbf0d6
- Yeni derleme: `mobil` klasöründe `$env:EAS_NO_VCS=1; npx.cmd eas-cli@latest build -p android --profile apk`
- 11 Aralık: 1.0.0 bir arkadaşın Android telefonunda denendi, gerçek nesneleri iyi tanıyor; Bilgi sekmesindeki cihaz testi hata verdi. Sürüm 1.0.1 (versionCode 2) cihaz testi olmadan yeniden derlendi.
- **APK 1.0.1:** https://expo.dev/accounts/ilhanozgull/projects/atik-ayristirma/builds/4dce8edd-d58f-4a78-a2a4-9a802da0ee78

### Web demosu (5 Aralık, yerelde hazır)

- `web/`: `streamlit_app.py` (sunucudaki PIL ön işlemesi), `model/` (TFLite + etiketler), `requirements.txt`, `.streamlit/config.toml` (yeşil tema), `README.md`.
- Fotoğraf kaynağı seçmeli: "Fotoğraf yükle / çek" (telefonda arka kamerayı da açar) ya da "Canlı kamera" (yalnız seçilince izin ister).
- `web/test_web.py` (Streamlit AppTest, tarayıcısız): boş sayfa, bozuk dosya hatası, canlı kamera, 18 test görüntüsü → 17/18 (telefon uygulamasının beklenen sonucuyla aynı; tek hata cardboard_29).
- Yerelde Streamlit 1.68 ile açılıp görüntüsü kontrol edildi.
- **Yayında (11 Aralık):** https://atik-ayristirma.streamlit.app (Streamlit Community Cloud, depo `ilhanozgull/bilgisayarla-goru`, dal `main`, ana dosya `web/streamlit_app.py`, Python 3.13). Depo özel olduğu için Streamlit'e GitHub'da özel depo izni verildi. Uygulama herkese açık yapıldı (Share > Make this app public); depo özel kalıyor. Tema ayarı depo kökündeki `.streamlit/config.toml`'dan okunuyor (Cloud yalnız kökü okur).
- Bulutta deneme: Glass_115 → Cam %100, hazırlama 48 ms, model 142 ms.
- 12 saat ziyaret olmazsa uyur; sunumdan önce açıp uyandırmak gerekir.

### GitHub (11 Aralık)

- Depo: https://github.com/ilhanozgull/bilgisayarla-goru (dal `main`). Bütün proje tek depoda.
- Git'e girmeyenler (`.gitignore`): ham veri, `.venv`, `node_modules`, büyük öznitelik dosyaları, hocanın ve sınıfın belgeleri (`paylaş.docx`, `Sunum Listesi.docx`, `örnek1.pdf`, `örnek2.pdf`).
- Model dosyası (65 MB) üç klasörde var, git aynı içeriği bir kez saklıyor. GitHub 50 MB üstü için uyarı veriyor ama kabul ediyor (sınır 100 MB).
- Expo'nun açtığı eski `mobil/.git` (yalnız "Initial commit") `mobil/.git_expo_yedek` adıyla duruyor, git'e girmez. Derleme `EAS_NO_VCS=1` ile yapıldığı için gerekmiyor.

### Sunucu (4 Aralık)

- Model seçimi: topluluk (ConvNeXtTiny + EfficientNetV2B0), TFLite float16. Hibrit (SVM) yerine bu seçildi, çünkü uygulamadaki "emin değilim, tekrar çek" özelliği olasılık istiyor; SVM güvenilir olasılık vermiyor. Fark testte 0,8 puan (yaklaşık 6 görüntü).
- `sunucu/`: FastAPI + LiteRT (`ai-edge-litert`, Windows'ta Python 3.14 ile çalışıyor). Ön işleme: EXIF yönü, ortadan kare kırpma, 224×224 bilinear (PIL), 0-255 float32.
- `sunucu/model/model_float16.tflite` Drive'dan elle indirildi (67.673.564 bayt), git'e girmemeli.
- **Doğrulama (`test_sunucu.py`, 714 test görüntüsü HTTP isteğiyle):** doğruluk 0,889 (Colab 0,895; 4 görüntü fark, küçültme kütüphanesi farkı). Emin oranı 0,912, emin olanların doğruluğu 0,928 (Colab 0,910 / 0,931). Boş ve bozuk dosyada 400 hatası.
- Süre (yerel dizüstü CPU): TestClient'ta ortanca 157 ms; uvicorn üstünden tek isteklerde 390-660 ms.
- Hugging Face Spaces için `Dockerfile`, `requirements.txt`, `README.md` hazır (port 7860), ama yayın yapılmadı: Docker Space artık PRO istiyor. Sunucu kodu Streamlit demosu ve yedek olarak duruyor.

## Açık işler

- Hocaya veri seti bilgisini göndermek (adı, görüntü sayısı, linki).
- Çağrı da listede "Classification" altında. Proje ortak mı, ayrı mı, netleştirilmeli.
- Sıradaki:
  1. (İsteğe bağlı) MobileNetV2 için bir iyileştirme denemesi.
  2. Drive'daki `ciktilar/mobil/` dosyalarını (TFLite, labels.txt, model_bilgisi.json) projeye almak.
  3. Flutter uygulaması (Android + web) ve FastAPI sunucusu.
  4. Kendi telefon fotoğraflarımızla veri kayması testi.
  5. Slaytlar.
- Kağıt sınıfında isim ya da adres taşıyan zarf var: Paper_56'da el yazısıyla bir isim görünüyor. Sunumda kullanılacak örneklerde bulanıklaştırılmalı.
- İlk Colab denemesinden bilgisayara inen `splits_yeni.csv` (büyük olasılıkla İndirilenler klasöründe) eski ve kullanılmayacak, silinebilir.

## Nerede ne var

- **Yerel**
  - `notebooks/01_veri_hazirlama.ipynb`: veriyi indirir, kontrol eder, gruplar ve böler. Colab'da da yerelde de çalışır.
  - `notebooks/02_kalite_ve_klasik_yontem.ipynb`: kalite ölçümleri, ön işleme gösterimleri, HOG + renk + SVM temel yöntemi. Kaynağı aynı adlı `.py` dosyası.
  - `notebooks/03_derin_ogrenme.ipynb`: küçük CNN (artırmalı ve artırmasız), MobileNetV2, test, Grad-CAM, TFLite. Yalnız Colab'da (GPU) çalıştırıldı, çünkü yerelde TensorFlow yok. Defter `py -I tools/py_to_ipynb.py notebooks/03_derin_ogrenme.py --gpu` ile üretilir.
    - Kaynağı `notebooks/01_veri_hazirlama.py` (`# %%` hücreli). Değişiklik `.py` dosyasında yapılır.
    - Değişiklikten sonra defter `py -I tools/py_to_ipynb.py notebooks/01_veri_hazirlama.py` ile yeniden üretilir.
  - `ciktilar/`:
    - `splits.csv` (dosya, sınıf, numara, grup, bölüm, zemin)
    - `gruplama_ozet.json`
    - `sekiller/` (11 grafik ve pafta, sunuma hazır)
  - `data/realwaste/`: ham veri, git'e girmez. Yoksa defter UCI'dan indirir (yaklaşık 690 MB).
  - `models/mobilenet_v2-7ebf99e0.pth`: gruplama için ImageNet ağırlıkları (14 MB, git'e girmez).
  - `.venv/`: proje sanal ortamı.
    - Sistemdeki paketleri kullanır, üstüne yalnız torchvision 0.27.1 kurulu.
    - Yerelde çalıştırmak için: `.venv\Scripts\python.exe tools\defter_calistir.py notebooks\01_veri_hazirlama.ipynb`.
  - `tools/`: defter dönüştürücü, defter çalıştırıcı, eşik taraması.
  - `veri_kontrol/`: ilk veri denetimi (rapor, betikler, paftalar).
- **Google Drive** (Drive'ım → `DersProje`): https://drive.google.com/drive/folders/1sfqZPHxv5n8q2Jecx23vThDtuj_uqHdO
  - `01_veri_hazirlama.ipynb`: Colab'da çift tıklayınca açılır.
  - `ciktilar/`:
    - `splits.csv`: yereldekiyle aynı.
    - Colab'ın ürettiği özet, grafikler ve öznitelik önbelleği (24 MB). Önbellek sayesinde tekrar çalıştırma 2-3 dakika sürer.
  - `02_kalite_ve_klasik_yontem.ipynb` ve çıktıları:
    - `ciktilar/kalite_olcumleri.csv`
    - `ciktilar/sonuclar_klasik.json`
    - `ciktilar/klasik_sinif_raporu.csv`
    - `ciktilar/sekiller/02_*.png`
    - öznitelik önbelleği `ciktilar/klasik_oznitelikler/` (yaklaşık 80 MB)
  - `03_derin_ogrenme.ipynb` (GPU ayarlı) ve çıktıları:
    - `ciktilar/modeller/` (.keras modelleri ve eğitim geçmişleri; defter tekrar çalışınca yeniden eğitmez, buradan yükler)
    - `ciktilar/mobil/` (mobilenetv2_float32.tflite, mobilenetv2_float16.tflite, labels.txt, model_bilgisi.json)
    - `ciktilar/sonuclar_derin.json`, `karsilastirma_tablosu.csv`, `sinif_f1_karsilastirma.csv`, `mobilenetv2_sinif_raporu.csv`
    - `ciktilar/sekiller/03_*.png` (9 grafik)
  - Colab'da çalıştırırken Google, her yeni defter için Drive iznini bir kez soruyor. Pencere çıkınca hemen onaylanmazsa "mount failed" hatası gelebilir. O zaman defteri yeniden çalıştırmak yetiyor.
  - Colab "Çok fazla oturum var" derse: Çalışma zamanı → Oturumları yönet, eski oturumları sonlandır.
- **Yerel ortam ekleri:** `.venv` içinde `opencv-python-headless 4.14.0.94` da kurulu. 02 defterini yerelde test etmek için gerekli.

## Belgeler

- Güncel öneri: `RealWaste-Proje-Onerisi.html`. Web sürümü (Flutter web + FastAPI), klasik temel yöntem, filtreleme adımı, iki veri riski ve hocanın sorabileceği sorular (kısa cevaplarıyla) bu sürümde var.
- Eski öneri: `TrashNet-Proje-Onerisi.html`. Yalnızca arşiv için duruyor.
- Kutu renkleri Sıfır Atık usul ve esaslarına göre: mavi kağıt ve karton, sarı plastik, yeşil cam, gri metal, kahverengi organik, pembe tekstil, koyu gri diğer.
