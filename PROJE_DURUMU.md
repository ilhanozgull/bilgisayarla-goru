# Proje durumu: Bilgisayarla Görü final projesi

Son güncelleme: 14 Aralık 2026

## BURADAN DEVAM (15 Aralık 2026 devir notu)

**Neredeyiz:** v3 seçildi (İlhan onayladı, 15 Aralık) ve web, mobil, sunucu klasörlerine yerleştirildi. Henüz **derlenmedi, commit edilmedi, GitHub'a gönderilmedi**; bu yüzden yayındaki Streamlit ve APK 1.0.1 hâlâ eski modelde. Rapor ve sunuma başlanmadı. Sunum 22 Aralık Salı.

**15 Aralık'ta yapılanlar:**
- 47 yeni telefon fotoğrafı etiketlendi ve üç model ölçüldü (sonuç aşağıdaki tabloda). v3 açık ara önde.
- v3 yerleştirildi: `web/model/`, `mobil/assets/model/`, `sunucu/model/` içindeki `model_float16.tflite` (md5 a3de3dd3…); `web/model/` ve `sunucu/model/` içindeki `model_bilgisi.json` Drive'daki `ciktilar/mobil_v3/` dosyasından (test 0,889, macro F1 0,893, eşik üstü %89, onların doğruluğu %95). `labels.txt` sırası aynı. Eski model yedeği `models/eski/` (git'e girmez).
- Metinler: `web/streamlit_app.py` ("Model ve yöntem hakkında": seçim, yeniden eğitim gerekçesi, eşik değerleri artık `model_bilgisi.json`'dan, ek veri kaynakları), `mobil/src/siniflar.ts` (0,889 / 0,893), `mobil/src/BilgiEkrani.tsx` (ek veri kaynakları paragrafı).
- Doğrulama: `sunucu/test_sunucu.py` 714 RealWaste test görüntüsünde 0,887 (Colab 0,889; 2 görüntü fark), eşik üstü 0,894, onların doğruluğu 0,947, ortanca 186 ms. `web/test_web.py` geçti, 18 görüntüde 17/18 (eskisiyle aynı, tek hata yine Cardboard_29). `npx tsc --noEmit` temiz.
- `mobil/app.json`: sürüm 1.0.2, versionCode 3.

**Sıradaki adımlar:**
1. **İlhan'ın onayıyla:** APK 1.0.2 derlemesi (`mobil` klasöründe `$env:EAS_NO_VCS=1; npx.cmd eas-cli@latest build -p android --profile apk`, ~8 dk), commit ve GitHub'a push (Streamlit `main` dalından kendini günceller). Commit'e girmemesi gereken: kökteki `sekiller-20261213T085133Z-1-001.zip`.
2. Push sonrası Streamlit'te bir fotoğrafla dene, yeni metin görünüyor mu bak.
3. **Android denemesi (İlhan, 17 Aralık'a kadar):** ödünç Android telefonda uçak modunda 5-10 fotoğraf, ekrandaki süreler, ekran görüntüsü, kısa ekran kaydı, mümkünse bellek kullanımı. Doğrudan 1.0.2 denensin. Bu fotoğraflar da Claude'a verilsin: başka telefonla çekildiği için v3'e bağımsız bir kontrol olur (v3 İlhan'ın ilk 103 fotoğrafıyla eğitildi, yeni 47'de ev avantajı olabilir).
4. **Seçilen modelin şekilleri ve hata analizi:** v3'ün `06_*` grafikleri Drive'da (`ciktilar/sekiller/`), yerele alınmadı. v3 için Grad-CAM ve zemin testi yapılmadı; `tools/zemin_testi.py` model yolunu `web/model/`dan okur. Yanlışlar parlaklık, keskinlik (`ciktilar/kalite_olcumleri.csv`) ve zemine göre ayrılacak.
5. **Rapor** (plan "Teslim edilecekler" bölümünde), sonra **HTML sunum**, sonra olası hoca soruları ve prova.

**Üç model, test doğruluğu:**

| Test | Eski (04, uygulamada) | v2 (05) | v3 (06) |
|---|---|---|---|
| RealWaste (714) | 0,895 | 0,882 | 0,889 |
| Ek veri (720) | 0,656 | 0,918 | 0,924 |
| TACO kesitleri (92) | 0,511 | 0,359 | 0,826 |
| Telefon, 103 fotoğraf | 0,340 | 0,476 | ölçülemez (eğitimde) |
| Telefon, ilk denemenin 19 nesnesi | 14/19 | 16/19 | 17/19 |
| **Telefon yeni, 47 fotoğraf / 24 nesne (15 Aralık)** | 0,362 | 0,468 | **0,638** |
| Telefon yeni, nesne başına | 0,516 | 0,574 | 0,698 |
| Telefon yeni, kutu rengi doğru | 0,638 | 0,723 | 0,851 |

**Yeni fotoğraflar (15 Aralık, adım 1-2 yapıldı):** 47 fotoğraf etiketlendi (tahminlere bakmadan), tür klasörlerine kopyalandı (asılları `data/telefon_yeni/` kökünde duruyor), etiketler `ciktilar/telefon_yeni_etiketleri.csv`, sonuç `ciktilar/telefon_yeni_testi.json` ve `_tahminleri.csv`. Eşleştirilmiş karşılaştırma: v3'ün düzeltip v2'nin bildiği 9, tersi 1 (McNemar p=0,021); eskiye karşı 14'e 1 (p=0,001). v3 ambalajlarda 6/8 (v2 2/8). Ortak zayıflıklar: kuru yapraklar (v3 3/9, çoğu "yemek atığı"), süt kutusu (3/7), ilaç kutusu (1/3, kağıt sanılıyor), kağıt bardak (0/2, hepsi karton). Etiket notları: süt kutuları karton, kağıt bardak kağıt, ambalajlı şeker plastik ambalaj sayıldı; Fatsu pet şişe ilk setteki şişeye benziyor ama farklı boy, tutuldu.

**Git:** Son commit `a23798f` (11 Aralık). 12-15 Aralık'taki bütün işler **commit edilmedi**. Commit'e girmemesi gereken: kökteki `sekiller-20261213T085133Z-1-001.zip` (33 MB, içindekiler yerleştirildi, silinebilir).

**Çalışma biçimi:** İlhan inisiyatif alınmasını istemiyor; model değiştirme, derleme, commit, push ve Colab başlatma öncesinde onay alınır. Kısa ve sade anlatım istiyor. Proje bireysel, rapor ve sunumda yalnız onun adı geçer. İlhan'ın telefonu iPhone, APK'yı kendisi deneyemez.

**Sunumda dürüst söylenecekler:**
- Uygulamadaki model hibrit değil, topluluk. Hibrit (ConvNeXt öznitelik + SVM) testte birinci (0,903), ama tek TFLite dosyasına çevrilemiyor ve "emin değilim" için güvenilir olasılık vermiyor.
- Model bazen zemine de bakıyor (Grad-CAM ve zemin testi). "Hep nesneye bakıyor" denmeyecek.
- Aşırı öğrenme var (ConvNeXt eğitim 0,999, doğrulama 0,885), erken durdurmayla en iyi tur seçildi.
- Veri kayması gerçek fotoğraflarla ölçüldü: RealWaste'te 0,895 olan model evde 0,340'a düştü. Ek veriyle yeniden eğitim bu yüzden yapıldı. Raporun en güçlü hikâyesi bu.
- 103 telefon fotoğrafı v3'ün eğitiminde, v3 için test olarak gösterilemez.

## Ne yapıyoruz

Sınıflandırma projesi: atığın fotoğrafından malzeme türünü bulan bir model, bir web sürümü ve bir mobil sürüm. Sunum 22 Aralık 2026, Salı. Hoca sınav kağıdındaki 4 soruyu (her biri 25 puan) soracak. Kağıt: `paylaş.docx`.

Proje bireysel: rapor ve sunumda yalnız İlhan Özgül'ün adı geçer.

## Kararlar

- **Veri seti: RealWaste** (4.752 görüntü, 9 sınıf, 524×524 RGB). TrashNet'in yerine seçildi, çünkü TrashNet hem az veri (2.527) hem de yalnızca beyaz zeminde çekilmiş. Kontrol raporu: `veri_kontrol/RealWaste_Kontrol_Raporu.md`.
- **Lisans:** sıkı olanı (CC BY-NC-SA 4.0) esas alıyoruz. Makaleye ve UCI DOI'sine atıf yapılacak.
- **Bölme grup bazlı:** aynı nesnenin fotoğrafları hep aynı sete düşüyor. Resmi dosya: `ciktilar/splits.csv`. Bütün eğitim defterleri bu dosyayı okur.
- **Gruplama kuralları** (MobileNetV2 ImageNet özniteliklerinde kosinüs benzerliği):
  - Benzerlik ≥ 0,88 ise her durumda aynı grup.
  - Aynı sınıf, numara farkı ≤ 3 ve benzerlik ≥ 0,70 ise aynı grup.
  - Aynı sınıf, numara farkı ≤ 50 ve benzerlik ≥ 0,83 ise aynı grup.
  - Eşikler paftalara gözle bakılarak ve 6 seçenek karşılaştırılarak seçildi (`tools/esik_tarama.py`).
- **Bölme yöntemi:** kendi kısa fonksiyonumuz `grup_bolme` (açgözlü, sınıf oranlarını koruyan, tohum 42). scikit-learn'ün `StratifiedGroupKFold`'u bırakıldı, çünkü farklı sürümlerde farklı bölme verdi: yerelde 711 test görüntüsü, Colab'da 760, camın test payı %21. Kendi fonksiyonumuz yalnız numpy'nin sabit rastgele üretecini kullanıyor, yerel ve Colab'da birebir aynı sonucu verdi.
- **Zemin tonu kısa yoluna karşı:** renk artırması, Grad-CAM, zemin türüne göre ayrı sonuç ve zemin testi yapıldı (13 Aralık). `splits.csv` içinde her görüntünün zemin tonu (`gri` ya da `soguk`) var.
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

### Eğitim eğrileri ve zemin testi (13 Aralık)

- **Eğitim/doğrulama eğrisi:** `ciktilar/sekiller/04_egriler_egitim_dogrulama.png` (`tools/egitim_egrileri.py`; sayılar Drive'daki eğitim geçmişinden, `ciktilar/egitim_gecmisi/`).
  - Seçilen turda ConvNeXtTiny eğitim 0,999 / doğrulama 0,885; EfficientNetV2B0 0,963 / 0,855. Aşırı öğrenme var (açık 11 puan). Doğrulama kaybı belirgin yükselmeden erken durdurma devreye girmiş.
- **Zemin testi** (`tools/zemin_testi_maske.py`, sonra `tools/zemin_testi.py`; sonuç `ciktilar/zemin_testi.json`): nesne maskesi çıkarılan 689 test görüntüsünde uygulamadaki TFLite model. Maskeler 60 görüntülük paftada gözle kontrol edildi; 25 görüntü (çoğu kenara taşan nesne) dışarıda.

  | Koşul | Doğruluk | Emin oranı |
  |---|---|---|
  | Özgün | 0,888 | 0,909 |
  | Zemin öbür beton tonuna kaydırılmış | 0,837 | 0,821 |
  | Düz gri / siyah / yeşil / kahverengi zemin | 0,730 / 0,676 / 0,618 / 0,604 | 0,655 / 0,567 / 0,528 / 0,450 |
  | Nesne silinmiş | 0,351 | 0,472 |

  - Karşılaştırma için: hep en çok görülen sınıfı söylemek 0,197, yalnız zemin tonuna bakmak 0,263.
  - Yorum: kararın çoğu nesneden geliyor, ama model zemine de duyarlı. En temiz ölçüm ton değişimi (5 puan kayıp).
  - Sınırlılık: düz renk zeminler yapay. Kesilen parçanın köşeli kenarı ve çevresindeki beton payı da sonucu bozuyor (karton duyarlılığı 0,97-0,98'e çıkıyor, yani birçok nesne kartona kayıyor). Nesne silinmiş görüntülerde gölge ve parça izi kalabiliyor. Gerçek ölçüm telefon fotoğraflarıyla yapılacak.
  - 03 defterindeki "zemin kısa yoluna dair belirgin iz yok" notu yalnız MobileNetV2'nin Grad-CAM'ine dayanıyordu; kazanan model için geçerli değil.
- `ciktilar/test_tahminleri.csv`: 714 test görüntüsünün tahmini ve güveni (hata analizi için). Doğruluk 0,889.

### İlk telefon denemesi (13 Aralık)

- iPhone + web demosu, 26 ekran görüntüsü (`data/telefon_ilk_deneme/`, git'e girmez; etiketli liste `ciktilar/telefon_denemesi_1.csv`, etiketler ekran görüntüsüne bakılarak verildi, tahminler görünürken).
- 7'si 9 sınıfın dışında (kol saati ×4, radyatör, deri eşya, içi dolu poşet). Kalan 19'da ilk tahmin 13 doğru; kutu rengi 15 doğru (süt kutusu kağıt sanıldı, ikisi de mavi). Kağıtta 8/8, öbürlerinde 5/11. Cam, yemek, bitki ve gerçek koli hiç denenmedi.
- Ek veri adayları (ikisi de Kaggle'da MIT, 13 Aralık'ta sayfadan okundu): Garbage Dataset (`sumn2u/garbage-classification-v2`, 13.348 görüntü, 10 sınıf) ve Recyclable and Household Waste (`alistairking/recyclable-and-household-waste-classification`, 15.000 görüntü, 30 sınıf, yarısı gerçek ortam). Karar (13 Aralık): ikisi de eklenip model yeniden eğitilecek.

### 05 defteri: ek veriyle yeniden eğitim (13 Aralık, Colab'da çalıştı)

- `notebooks/05_ek_veri_ile_egitim.ipynb` (kaynağı aynı adlı `.py`). Aynı iki ağ ve 04'ün tarifi; eğitime Garbage Dataset ve ev atığı setinin `real_world` klasörleri ekleniyor (kaynak ve sınıf başına en fazla 500).
- Alınmayanlar: pil, kağıt bardak, köpük. Bitki için ek veri yok, yalnız RealWaste'ten öğreniliyor.
- RealWaste doğrulama/test bölümleri aynı kalıyor. Ek veri benzerlik gruplarına göre %80/%10/%10 bölünüyor (`ciktilar/ek_veri.csv`). Eşik 0,80: Keras MobileNetV2 öznitelikleri 01'dekinden farklı, 0,88 eşiği 01'in benzer çiftlerinin yalnız %27'sini yakalıyordu.
- Geçme koşulu (önceden yazıldı): ek doğrulamada macro F1 artacak ve RealWaste doğrulamasında kayıp 0,03'ü geçmeyecek. Telefon fotoğrafları seçime girmez, iki model sonra onlarla sınanır.
- Çıktılar eski dosyaların üstüne yazmaz: `ciktilar/mobil_v2/`, `modeller/v2_*`, `sekiller/05_*`, `sonuclar_ek_veri.json`.
- Yerelde sahte veriyle baştan sona denendi (TensorFlow 2.22, 1+1 tur, TFLite çevirisi ve kaldığı yerden devam dahil). 
- **Sonuç (Colab T4, eğitim 45 dakika, 9.326 eğitim görüntüsü: RealWaste 3.323, Garbage 3.173, ev atığı 2.830):**

  | Doğruluk / macro F1 | Eski model | Yeni model |
  |---|---|---|
  | RealWaste test (714) | 0,895 / 0,900 | 0,882 / 0,887 |
  | Ek veri test (720) | 0,656 / 0,640 | 0,918 / 0,918 |
  | RealWaste doğrulama F1 | 0,894 | 0,879 |
  | Ek doğrulama F1 | 0,626 | 0,919 |

  - Geçme koşulu sağlandı (ek +0,292, RealWaste kaybı 0,014). Son karar telefon fotoğraflarından sonra.
  - RealWaste'te en çok düşen sınıf diğer çöp: F1 0,792'den 0,719'a. Karton yükseldi: 0,825'ten 0,864'e.
  - Dikkat: ek verinin örnek paftasında birçok görüntü beyaz zeminli ya da stok fotoğraf gibi. Ek testteki artışın bir kısmı bu tarza alışmaktan olabilir.
  - Model Drive'da: `ciktilar/mobil_v2/model_float16.tflite` (67,8 MB). Web ve mobil hâlâ eski modeli kullanıyor.
- Son gün: 16 Aralık akşamı. Yetişmezse ya da iyi çıkmazsa eski modelle devam.

### Telefon testi: 103 fotoğraf (14 Aralık)

- 30 farklı nesne, yarısı açık renk örtüde (52), yarısı ahşap masada (51). Fotoğraflar `data/telefon/<tür>/` (git'e girmez), etiketler `ciktilar/telefon_etiketleri.csv`. Etiketler tahminlere bakılmadan verildi. Bitki yok; kağıt 2, cam 2 nesne.
- Etiket kuralları: kalem ve çakmak "diğer çöp" (RealWaste'te kalemler orada), küçük ürün kutuları karton, çikolata/cips ambalajları plastik. Renkli ambalajlar RealWaste'te neredeyse yok, o yüzden ayrıca raporlanıyor.
- Betik: `tools/telefon_testi.py`; sonuç `ciktilar/telefon_testi.json`, `ciktilar/telefon_tahminleri.csv`.

  | | Eski model | Yeni model (05) |
  |---|---|---|
  | Doğruluk (103 fotoğraf) | 0,340 | 0,476 |
  | Nesne başına | 0,382 | 0,518 |
  | Kutu rengi doğru | 0,485 | 0,660 |
  | Ambalajlar hariç (75) | 0,467 | 0,560 |
  | Yalnız ambalajlar (28) | 0,000 | 0,250 |
  | Emin olup yanılan | 47 | 31 |

- Yeni modelde düzelen: tekstil 11/12, yemek 6/6, şampuan şişesi 4/4. Düzelmeyen: küçük karton kutular 0/19 (hepsi kağıt sanılıyor, kutu rengi yine mavi), kahverengi şurup şişesi 0/4 (plastik), ambalajlar 7/28, stick deodorant 1/5 (metal).
- Neden arandı: fotoğraflar karanlık (ortalama parlaklık 97, RealWaste 155), ama parlaklığı düzeltmek ve yakın kırpmak yalnız 1-2 puan değiştirdi. Sorun ışık ya da kadraj değil, bu nesne tiplerinin eğitimde az olması.
- Yeni TFLite modeli yerelde: `models/v2/model_float16.tflite` (git'e girmez). Bilgisayardaki ön işlemeyle RealWaste testinde 0,874 (Colab 0,882).
- Web ve mobil hâlâ eski modeli kullanıyor.

### 06 defteri: ikinci tur (14 Aralık, Colab'da çalıştı)

- `notebooks/06_telefon_ve_ambalaj.ipynb`. 05'in verisine eklenenler: TACO kesitleri (Zenodo 3587843, CC BY 4.0, 2,7 GB), Garbage Dataset'ten ek 400 cam + 400 karton, ev atığı setinin `default` klasöründen karton ambalaj ve cam kozmetik şişesi, telefonla çekilen 103 fotoğraf (her turda 4 kez; `tools/telefon_paketi.py`).
- **103 telefon fotoğrafı bu modelde eğitimde kullanılıyor, artık v3 için test değil.** Eski model ve v2 için yukarıdaki sonuçlar geçerli. v2 ile v3 başka nesnelerin yeni fotoğraflarıyla (yaklaşık 40) karşılaştırılacak.
- Aday olma koşulu (önceden yazıldı): RealWaste doğrulamasında eskiye göre kayıp ≤ 0,03, ek doğrulamada v2'ye göre kayıp ≤ 0,02, TACO doğrulamasında v2'den iyi.
- Çıktılar: `ciktilar/mobil_v3/`, `modeller/v3_*`, `sekiller/06_*`, `sonuclar_v3.json`. Yerelde sahte veriyle baştan sona denendi; TACO kesitleri 29 gerçek fotoğrafta gözle kontrol edildi.
- **Sonuç (11.983 eğitim görüntüsü, eğitim 55 dakika), test doğruluğu / macro F1:**

  | Test seti | Eski | v2 (05) | v3 (06) |
  |---|---|---|---|
  | RealWaste (714) | 0,895 / 0,900 | 0,882 / 0,887 | 0,889 / 0,893 |
  | Ek veri (720) | 0,656 / 0,640 | 0,918 / 0,918 | 0,924 / 0,922 |
  | TACO kesitleri (92) | 0,511 / 0,543 | 0,359 / 0,482 | 0,826 / 0,785 |

  - Aday olma koşulu sağlandı: RealWaste kaybı 0,013, ek veride v2'den 0,006 iyi, TACO'da +0,280.
  - RealWaste "diğer çöp" F1 0,795 (eski 0,792, v2 0,719): v2'deki düşüş geri geldi.
  - Ön ölçüm, 13 Aralık denemesinin 19 uygun nesnesi (hiçbir modelin eğitiminde yok; ekran görüntüsünden kesilmiş kareler): eski 14/19, v2 16/19, v3 17/19. Emin olup yanılan: 4, 3, 0. Az sayıda ve 8'i kağıt olduğu için yalnız ön fikir.
  - v3 yerelde: `models/v3/model_float16.tflite` (git'e girmez). Bilgisayardaki ön işlemeyle RealWaste testinde 0,887 (eski 0,889).
  - Son karar, eğitimde olmayan nesnelerin yeni telefon fotoğraflarıyla verilecek. Web ve mobil hâlâ eski modeli kullanıyor.

## Yol haritası (5 Aralık kararı: model telefonda + Streamlit web demosu)

Güncel sıra için en üstteki "BURADAN DEVAM" bölümüne bakın. Buradaki liste platform kararlarının gerekçesidir.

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

## Teslim edilecekler (12 Aralık kararı)

1. **Rapor:** `örnek1.pdf` (60 sayfa) ve `örnek2.pdf` gibi, projedeki her şeyi anlatan ayrıntılı belge.
2. **Sunum:** ayrı ve kısa, HTML. Neden bu model, doğruluğu diğerlerine göre ne kadar, hibrit ve topluluk farkı, mobilde ve webde ne seçildi ve neden.

Anlatımda dikkat: testte birinci olan model hibrit (ConvNeXtTiny öznitelik + SVM, doğruluk 0,903), uygulamada çalışan model ise topluluk (ConvNeXtTiny + EfficientNetV2B0, 0,895). Nedenleri "Sunucu" bölümünde ve 04 defterinin 8. adımında.

### Rapor planı (13 Aralık, yaklaşık 58 sayfa, örnek 1 gibi sayfa sayfa PDF)

Sıra hocanın 4 sorusunu izler. İlhan planı gördü, itiraz etmedi; rapora başlama onayı henüz yok ("yeni oturumda geçeriz").

| Bölüm | İçerik | Sayfa |
|---|---|---|
| Kapak, içindekiler | | 2 |
| 1. Problem (Soru 1) | Atık ayrıştırma, 9 sınıf, neden macro F1 | 4 |
| 2. Veri seti | RealWaste, lisans, çekim koşulları, sınıf dağılımı, kalite | 7 |
| 3. Ön işleme ve bölme | Filtre denemeleri, grup bazlı bölme, sızıntı kontrolü, artırma | 7 |
| 4. Klasik yöntem (Soru 2) | HOG + renk + SVM | 4 |
| 5. Derin öğrenme | Küçük CNN, 5 hazır model, hibrit ve topluluk, aşırı öğrenme, TFLite | 8 |
| 6. Sonuçlar (Soru 3) | Karşılaştırma, karışıklık matrisi, ROC/PR, neden topluluk | 8 |
| 7. Hata analizi | Yanlış örnekler, Grad-CAM, zemin testi, veri kayması ve yeniden eğitim, sınırlılıklar | 7 |
| 8. Mobil ve web (Soru 4) | Ekranlar, entegrasyon, hız, neden Expo ve Streamlit | 8 |
| 9. Sonuç ve kaynakça | IEEE biçimi | 3 |

Plan yeniden eğitimden önce yapıldı; 5-7. bölümlere v2 ve v3 turları eklenecek. Ek veri kaynakları da kaynakçaya girecek: Garbage Dataset (Kaggle `sumn2u/garbage-classification-v2`, MIT; arXiv 2602.10500), Recyclable and Household Waste (Kaggle `alistairking/...`, MIT), TACO (Zenodo 10.5281/zenodo.3587843, CC BY 4.0).

## Diğer notlar

- Veri seti bilgisi (adı, görüntü sayısı) hocaya gönderildi. Ek veri setleri gönderilen bilgide yok.
- Paper_56'da el yazısıyla bir isim görünüyor. `data/telefon_ilk_deneme` içindeki bazı karelerde de belge, mühür ve defter yazısı var. Rapor ve sunumda bunlar bulanıklaştırılmalı ya da kullanılmamalı.
- `web/test_web.py` 12 Aralık'ta düzeltildi: 18 görüntüyü silinen `mobil/assets/test/` yerine `data/realwaste/` klasöründen okuyor (17/18).
- Drive'daki 01 defteri eski metinle duruyor (içinde "Ekipte herkes" yazıyor); yereldeki düzeltildi.
- Bitki için ek veri yok, yalnız RealWaste'ten öğreniliyor. Yeni fotoğraflarda ayrıca bakılmalı.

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
    - `sekiller/` (36 grafik ve pafta; 05 ve 06 defterlerininkiler yalnız Drive'da)
    - `egitim_gecmisi/` (topluluğun iki ağının tur tur kayıp ve doğruluğu)
    - `zemin_testi.json`, `test_tahminleri.csv`, `telefon_*.csv`, `telefon_testi.json`
  - `data/realwaste/`: ham veri, git'e girmez. Yoksa defter UCI'dan indirir (yaklaşık 690 MB).
  - `models/mobilenet_v2-7ebf99e0.pth`: gruplama için ImageNet ağırlıkları (14 MB, git'e girmez).
  - `.venv/`: proje sanal ortamı.
    - Sistemdeki paketleri kullanır, üstüne yalnız torchvision 0.27.1 kurulu.
    - Yerelde çalıştırmak için: `.venv\Scripts\python.exe tools\defter_calistir.py notebooks\01_veri_hazirlama.ipynb`.
  - `data/telefon/` (103 fotoğraf, tür klasörlerinde), `data/telefon_egitim.zip` (06 defterinin paketi), `data/telefon_ilk_deneme/` (26 ekran görüntüsü, `kesik/` içinde kesilmiş kareler). Hiçbiri git'e girmez.
  - `models/v2/`, `models/v3/`: yeni TFLite modelleri (git'e girmez, Drive'da `ciktilar/mobil_v2` ve `mobil_v3`).
  - `notebooks/05_ek_veri_ile_egitim` ve `06_telefon_ve_ambalaj` (`.py` kaynak, `.ipynb` Colab).
  - `sunucu/.venv`: Streamlit ve LiteRT burada; web testi ve telefon testleri bununla çalışır.
  - `tools/`: defter dönüştürücü, defter çalıştırıcı, eşik taraması, `egitim_egrileri.py`, `zemin_testi_maske.py` + `zemin_testi.py`, `telefon_testi.py`, `telefon_paketi.py`, `ilk_deneme_testi.py`.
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
  - `05_ek_veri_ile_egitim.ipynb`, `06_telefon_ve_ambalaj.ipynb` ve çıktıları: `ciktilar/mobil_v2`, `mobil_v3`, `modeller/v2_*`, `v3_*`, `ek_veri.csv`, `ek_veri_v3.csv`, `sonuclar_ek_veri.json`, `sonuclar_v3.json`, `sekiller/05_*`, `06_*`.
  - Hesapta Colab Pro var. İnternet kesilince defter Google tarafında çalışmaya devam ediyor; sayfada uzun süre "Bağlanıyor" yazabilir, Drive'daki yeni dosyalardan ilerleme izlenir. TACO indirmesi (Zenodo) 30 dakika kadar sürebiliyor.
  - Claude'un Drive bağlantısı 10 MB üstünü indiremiyor; modeller tarayıcıdan indirilir. Küçük dosyaları Drive'a yükleyebiliyor. Drive izin penceresini İlhan onaylar.
  - Colab "Çok fazla oturum var" derse: Çalışma zamanı → Oturumları yönet, eski oturumları sonlandır.
- **Yerel ortam ekleri:** `.venv` içinde `opencv-python-headless 4.14.0.94` da kurulu. 02 defterini yerelde test etmek için gerekli.

## Belgeler

- Güncel öneri: `RealWaste-Proje-Onerisi.html`. Web sürümü (Flutter web + FastAPI), klasik temel yöntem, filtreleme adımı, iki veri riski ve hocanın sorabileceği sorular (kısa cevaplarıyla) bu sürümde var.
- Eski öneri: `TrashNet-Proje-Onerisi.html`. Yalnızca arşiv için duruyor.
- Kutu renkleri Sıfır Atık usul ve esaslarına göre: mavi kağıt ve karton, sarı plastik, yeşil cam, gri metal, kahverengi organik, pembe tekstil, koyu gri diğer.
