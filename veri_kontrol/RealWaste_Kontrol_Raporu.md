# RealWaste veri seti kontrol raporu

Tarih: 28 Kasım 2026. Kontrol edilen dosya: UCI'ın resmi `realwaste.zip` dosyası (688.545.323 bayt). 4.752 görüntünün hepsi tek tek açılıp ölçüldü.

## Sonuç

Veri seti seçilebilir. Bozuk dosya, eksik dosya ya da birebir aynı kopya yok. Sayılar resmi kaynaklarla tutuyor. Projeyi etkileyen iki risk var: aynı nesne birden çok kez çekilmiş, ve zemin tonu sınıfa göre değişiyor. İkisi de yöntem bölümünde önlem alınarak yönetilebilir. Ayrıntılar aşağıdaki "Riskler ve önlemler" bölümünde.

## Hocaya yazılacak bilgi

| Alan | Değer |
|---|---|
| Veri Seti Adı | RealWaste (Single, Iranmanesh ve Raad, 2023) |
| Görüntü Sayısı | 4752 |
| Veri Seti Linki | https://archive.ics.uci.edu/dataset/908/realwaste |

## Doğrulanan bilgiler

| Bilgi | Değer | Nasıl doğrulandı |
|---|---|---|
| Görüntü sayısı | 4.752 | Dosyalar sayıldı. UCI ve GitHub da aynı sayıyı veriyor. UCI'daki "4.753", README dosyasının da sayılmasından geliyor. |
| Sınıflar | Plastik 921, Metal 790, Kağıt 500, Diğer çöp 495, Karton 461, Bitki 436, Cam 420, Yemek atığı 411, Tekstil 318 | Dosyalar sayıldı, README ile birebir aynı |
| Dengesizlik | En büyük sınıf / en küçük sınıf = 921 / 318 ≈ 2,9 | Hesaplandı |
| Format | Hepsi JPEG, RGB (3 kanal), 524×524 piksel | Her dosya açıldı |
| JPEG kalitesi | Yaklaşık 95. Bu, nicemleme tablosundan çıkarılan bir tahmin. | Ölçüldü |
| Dosya boyutu | 48 ile 249 KB arası, ortanca 137 KB | Ölçüldü |
| Bozuk ya da açılmayan dosya | 0 | Her dosya hem `verify` hem `load` ile açıldı |
| Birebir aynı dosya (MD5) | 0 | Ölçüldü |
| Dosya numaraları | Her sınıfta 1'den N'e kadar boşluksuz | Ölçüldü |
| EXIF (kamera bilgisi) | Hiçbir dosyada yok | Ölçüldü |
| Çekim | Gerçek çöp tesisinde (Wollongong, Avustralya), ev atığı denetimi sırasında. Belediye, geri dönüşüm ve organik atık kutularından alınan nesneler yukarıdan, beton zemin üstünde çekilmiş. Çoğu karede tek nesne var. | Makale ve görsel kontrol |
| Lisans | UCI sayfası: CC BY 4.0. İndirilen zip'teki README, GitHub ve makalenin kaynakçası: **CC BY-NC-SA 4.0** | Üç kaynak okundu |

## Kalite ölçümleri

- **Parlaklık** (0-255 arası ortalama gri seviye): en düşük 110, ortanca 157, en yüksek 187. Aşırı karanlık ya da aşırı parlak (patlamış) görüntü yok. Piksellerinin %5'inden fazlası beyaza patlamış tek bir görüntü bile yok. 37 görüntüde piksellerin %5'ten fazlası çok koyu. Bunlar karanlık çekim değil, koyu renkli nesneler: toprak ve yaprak yığını, siyah çorap, alüminyum folyo (bkz. `gorseller/s3_darkest.png`).
- **Keskinlik** (Laplacian varyansı): en düşük 97, ortanca 2.613, en yüksek 44.617. En düşük skorlar bulanık çekimlerden değil, düz yüzeyli nesnelerden geliyor (beyaz kapak, şeffaf cam). Gözle bakıldığında belirgin bulanık görüntü yok (bkz. `gorseller/s3_blurriest.png`). Bu ölçü dokuya da bağlı: cam sınıfının ortancası 747, bitki sınıfının 12.976.
- **Gürültü** (Immerkær yöntemiyle tahmin edilen σ): ortanca 7,1. Bu ölçü de dokudan etkileniyor: bitki sınıfında 23, cam sınıfında 3,6.

## Riskler ve önlemler

### 1. Aynı nesnenin birden çok fotoğrafı var (sızıntı riski)

Gözle doğrulanan örnekler (bkz. `gorseller/s7_same_object_check.png`):
- Metal_3 ve Metal_5: aynı boya kutusu
- Plastic_29 ve Plastic_30: aynı mavi saksı, farklı açıdan
- Plastic_1 ve Plastic_2: aynı süt şişesi
- Food Organics_81 ve 82: aynı yığın
- Uzak numaralı örnekler de var: Plastic_688 ve Plastic_733 aynı ambalaj, Cardboard_132 ve Cardboard_158 aynı kahve bardağının iki yüzü.

Görüntüler rastgele bölünürse aynı nesne hem eğitim hem test setine düşer. Bu da sonucu olduğundan iyi gösterir. Makale de test setini rastgele seçtiğini yazıyor, bu yüzden makaledeki %88-89'luk sonuç biraz iyimser olabilir.

Algısal hash (pHash/dHash) bu tekrarları yakalayamıyor, çünkü düz zemin hash'e baskın çıkıyor. Hash'i birbirine yakın çıkan çiftlerin yaklaşık yarısı farklı sınıflardan (pHash ≤ 12 ve dHash ≤ 14 olan 419 çiftin 222'si).

**Önlem:** Bölmeden önce benzer görüntüleri gruplayıp her grubu tek parça olarak aynı sete koymak.
- Grupları, önceden eğitilmiş bir CNN'in öznitelik vektörleri arasındaki kosinüs benzerliğiyle bulmak. Ardışık dosya numaraları da yardımcı ipucu olarak kullanılabilir.
- Bölmeyi `StratifiedGroupKFold` ya da `GroupShuffleSplit` ile yapmak.
- Raporda "her test görüntüsünün eğitim setindeki en yakın komşusu" kontrolünü göstermek.

**Uygulandı (28 Kasım 2026):** `notebooks/01_veri_hazirlama.ipynb` ve çıktısı `ciktilar/splits.csv`.
- Gruplama, MobileNetV2 (ImageNet) özniteliklerinin kosinüs benzerliğiyle yapıldı. Üç kural var:
  - Benzerlik ≥ 0,88 ise her durumda aynı grup.
  - Numara farkı ≤ 3 ve benzerlik ≥ 0,70 ise aynı grup.
  - Numara farkı ≤ 50 ve benzerlik ≥ 0,83 ise aynı grup.
- 714 çok görüntülü grup çıktı. Gözle doğrulanmış 15 aynı-nesne çiftinden 14'ü yakalandı.
- Bölme, sınıf oranlarını koruyan kendi kısa fonksiyonumuzla yapıldı (`grup_bolme`). scikit-learn'ün `StratifiedGroupKFold`'u farklı sürümlerde farklı bölme verdiği için bırakıldı. Sonuç: 3.323 eğitim, 715 doğrulama, 714 test görüntüsü. Yerel ve Colab sonucu birebir aynı.
- Eğitimde 0,85 üstü benzeri olan test görüntüsü: aynı oranlı rastgele bölmede 72, grup bazlı bölmede 7.
- Kalan sınırlılık: aynı nesnenin çok farklı açılardan çekilmiş fotoğrafları (ör. saksının üstü ve altı, benzerlik 0,65) gruplanamıyor. Bu yüzden kalan sızıntı küçük ama sıfır değil.

### 2. Zemin tonu sınıfa göre değişiyor (kısa yol öğrenme riski)

Görüntülerin kenarlarındaki zemin rengine bakınca iki küme çıktı: "soğuk/mavimsi" (%34,9) ve "gri/sıcak" (%65,1). Muhtemelen farklı gün ya da farklı ışık koşulunda çekilmiş. Soğuk zemin oranı sınıfa göre çok farklı:

| Sınıf | Soğuk zemin oranı |
|---|---|
| Cam | %74,8 |
| Karton | %63,6 |
| Yemek atığı | %56,9 |
| Plastik | %47,7 |
| Kağıt | %30,4 |
| Metal | %17,3 |
| Diğer çöp | %11,9 |
| Tekstil | %8,5 |
| Bitki | %0,9 |

Yalnızca kenardaki zemin renginden (3 sayı: R, G, B) sınıf tahmin eden basit bir model %37,5 doğruluk aldı (macro F1 0,354). Her şeye en büyük sınıfı söyleyen tahminin doğruluğu %19,4. Yani model nesneye değil zemine bakarak da bir şey öğrenebilir.

**Önlem:**
- Eğitimde renk ve beyaz dengesi artırması yapmak (ton, doygunluk, parlaklık).
- Grad-CAM ile modelin nesneye mi zemine mi baktığını göstermek.
- Test sonucunu iki zemin kümesi için ayrı ayrı raporlamak.

Bu bulgu Soru 3'ün açıklanabilirlik ve sınırlılıklar maddesi için doğrudan malzeme.

### 3. Lisans iki kaynakta farklı

UCI sayfası CC BY 4.0 diyor. İndirilen dosyanın içindeki README ise CC BY-NC-SA 4.0 diyor. Güvenli olan, sıkı lisansı (CC BY-NC-SA 4.0) esas almak:
- Ticari olmayan kullanım: ders projesi uygun.
- Atıf zorunlu.
- Veri türetilip paylaşılırsa aynı lisansla paylaşılmalı.

### 4. Makaledeki sayı farklı

Makale 4.808 görüntüden söz ediyor, yayımlanan sürümde 4.752 görüntü var. Aradaki 56 görüntünün açıklaması yok. Biz yayımlanan sürümü kullanıyoruz.

### 5. Kamera bilgisi yok

Makalede kamera modeli yazmıyor, dosyalarda EXIF bilgisi silinmiş. Sunumda şöyle söylenebilir: "Kamera modeli belirtilmemiş. Görüntüler gün ışığında, yukarıdan, beton zemin üstünde çekilmiş ve 524×524'e küçültülmüş." Tam çözünürlüklü görüntüler yalnızca yazarlardan istenerek alınabiliyor.

### 6. Kişisel bilgi

Görüntüler insanları değil atıkları gösteriyor. Yine de kağıt sınıfında en az bir zarfın üstünde el yazısıyla bir isim var (Paper_56). Belge, fatura ya da zarf gibi atıklarda başka kişisel bilgi de olabilir. Sunumda ya da raporda gösterilen örneklerde bu tür bilgiler bulanıklaştırılmalı.

### 7. Demo ortamı

Eğitim görüntülerinin hepsi gri beton zemin üstünde, yukarıdan çekilmiş. Demoda nesne düz gri bir zemine konup yukarıdan çekilirse sonuç daha iyi olur. Ahşap masa ya da renkli bir zemin veri kaymasına yol açar. Bunu kendi çektiğimiz 60-100 fotoğrafla ölçüp Soru 3'te gösterebiliriz.

## Makaledeki referans sonuçlar (kendi test setlerinde)

| Model | Doğruluk |
|---|---|
| Inception V3 | %89,19 (kesinlik 91,34, duyarlılık 87,73, F1 90,25) |
| DenseNet121 | %89,19 |
| MobileNetV2 | %88,15 |
| InceptionResNetV2 | %87,32 |
| VGG-16 | %85,65 |

- En zayıf sınıflar: diğer çöp (%74) ve karton (%80,44).
- Bilinen karışmalar: plastik ↔ cam (şeffaflık), karton ↔ kağıt/metal/plastik (baskılı ambalaj).
- Aynı modeller temiz, stüdyo tipi görüntülerle eğitildiğinde (TrashNet tabanlı DiversionNet) gerçek atıkta en fazla %49,69 doğruluk almış.

## Kaynaklar

- Single, S., Iranmanesh, S., Raad, R. (2023). RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning. *Information*, 14(12), 633. https://doi.org/10.3390/info14120633
- Single, S., Iranmanesh, S., Raad, R. (2023). RealWaste [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G
- Yazarların deposu: https://github.com/sam-single/realwaste

## Yeniden üretme

```powershell
cd C:\Users\ilhan\PycharmProjects\DersProje\veri_kontrol\scripts
py -I analyze.py <RealWaste klasörü> <çıktı klasörü>
py -I dups_and_sheets.py <çıktı klasörü>\images.csv <RealWaste klasörü> <çıktı klasörü>
py -I background_and_seq.py <çıktı klasörü>\images.csv <RealWaste klasörü> <çıktı klasörü>
```

Gerekenler: Pillow, numpy, scipy, scikit-learn. Ham veri bu klasörde tutulmuyor, UCI'dan yeniden indirilebilir.
