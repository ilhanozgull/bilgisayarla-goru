# %% [markdown]
# # 03 · Derin öğrenme: küçük CNN ve MobileNetV2
#
# Bu defter iki derin öğrenme modelini eğitir ve 02 defterindeki klasik yöntemle karşılaştırır:
# - **Küçük CNN:** sıfırdan eğitilen, yaklaşık 0,4 milyon parametreli bir ağ. Derin öğrenme tarafının temel modeli.
# - **MobileNetV2:** ImageNet'te önceden eğitilmiş, telefonda hızlı çalışan bir ağ (transfer learning). Ana model.
#
# Aşırı öğrenmeyi göstermek için küçük CNN bir de veri artırmasız eğitilir, iki koşunun eğrileri yan yana konur. Sonra test seti bir kez ölçülür, Grad-CAM ile modelin görüntünün neresine baktığı gösterilir ve ana model mobil uygulama için TFLite'a çevrilir.
#
# **Girdiler:**
# - `ciktilar/splits.csv` (01 defteri)
# - `ciktilar/sonuclar_klasik.json` (02 defteri, karşılaştırma için)
#
# **Çıktılar:**
# - `ciktilar/modeller/`: eğitilen modeller
# - `ciktilar/mobil/`: TFLite modelleri, `labels.txt`, `model_bilgisi.json`
# - `ciktilar/sonuclar_derin.json`
# - `ciktilar/sekiller/03_*.png`
#
# **Colab'da çalıştırma:**
# - Çalışma zamanı türü GPU olmalı. Defter açılınca T4 GPU seçilir. Seçilmezse: Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU.
# - Sonra Tümünü çalıştır. Yaklaşık 25-35 dakika sürer.
# - Eğitilen modeller Drive'a kaydedilir. Defter tekrar çalıştırılırsa yeniden eğitmez, kayıtlı modeli yükler. Yeniden eğitmek için `YENIDEN_EGIT = True` yapın.

# %%
# 1) Ayarlar
# Standart kütüphaneler
import json
import os
import random
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

# Sayısal işlemler ve tablolar
import numpy as np
import pandas as pd

# Kod defterde mi, düz betik olarak mı çalışıyor?
try:
    get_ipython  # noqa: F821  (yalnız Jupyter/Colab'da tanımlı)
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
# Colab'da mı çalışıyor?
IN_COLAB = "google.colab" in sys.modules

# Grafik çizme
import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# TensorFlow: derin öğrenme kütüphanesi. Keras: ağları kolayca kurmak için arayüzü
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import keras
from keras import layers

# Tohum sabit: ağ her çalıştırmada aynı rastgele sayılarla başlar
SEED = 42
keras.utils.set_random_seed(SEED)  # python, numpy ve tensorflow tohumları

YENIDEN_EGIT = False   # True: kayıtlı modeller olsa bile yeniden eğit
HIZLI_DENEME = False   # True: her model 2 tur eğitilir (yalnız kodun çalıştığını denemek için)

# Klasörler: Colab'da çıktılar Drive'a, bilgisayarda proje klasörüne yazılır
DRIVE_KULLAN = True
if IN_COLAB:
    DATA_ROOT = Path("/content/data")
    OUT_DIR = Path("/content/ciktilar")
    if DRIVE_KULLAN:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT_DIR = Path("/content/drive/MyDrive/DersProje/ciktilar")
else:
    # Bilgisayarda: proje klasörünü bul
    if "__file__" in globals():
        ROOT = Path(__file__).resolve().parents[1]
    else:
        ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_ROOT = ROOT / "data"
    OUT_DIR = ROOT / "ciktilar"

# Veri, şekil, model ve mobil klasörleri; yoksa oluşturulur
DATA_DIR = DATA_ROOT / "realwaste" / "RealWaste"
FIG_DIR = OUT_DIR / "sekiller"
MODEL_DIR = OUT_DIR / "modeller"
MOBIL_DIR = OUT_DIR / "mobil"
for d in (DATA_ROOT, OUT_DIR, FIG_DIR, MODEL_DIR, MOBIL_DIR):
    d.mkdir(parents=True, exist_ok=True)
SPLITS_YOLU = OUT_DIR / "splits.csv"

# Veri setinin resmi adresi ve beklenen dosya boyutu (bayt)
UCI_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
ZIP_BOYUT = 688_545_323
# Sınıfların Türkçe adları
TR = {
    "Cardboard": "Karton", "Food Organics": "Yemek atığı", "Glass": "Cam", "Metal": "Metal",
    "Miscellaneous Trash": "Diğer çöp", "Paper": "Kağıt", "Plastic": "Plastik",
    "Textile Trash": "Tekstil", "Vegetation": "Bitki",
}
KUTU = {  # Sıfır Atık renk kodları (mobil uygulamada gösterilecek)
    "Cardboard": "Mavi", "Paper": "Mavi", "Plastic": "Sarı", "Glass": "Yeşil", "Metal": "Gri",
    "Food Organics": "Kahverengi", "Vegetation": "Kahverengi", "Textile Trash": "Pembe",
    "Miscellaneous Trash": "Koyu gri",
}

# Eğitim ayarları
GORUNTU = 224                      # model girişi 224×224×3, 0-255 RGB
BATCH = 32
EPOCH_KUCUK, SABIR_KUCUK, LR_KUCUK = 60, 8, 1e-3      # küçük CNN
EPOCH_BAS, SABIR_BAS, LR_BAS = 15, 4, 1e-3            # MobileNetV2, 1. aşama: yalnız yeni katmanlar
EPOCH_INCE, SABIR_INCE, LR_INCE = 25, 5, 1e-5         # MobileNetV2, 2. aşama: ince ayar
INCE_AYAR_BASLANGIC = "block_13_expand"               # MobileNetV2'nin bu katmandan sonrası ince ayarda açılır
# Deneme kipinde yalnız 2 tur: amaç kodun çalıştığını görmek
if HIZLI_DENEME:
    EPOCH_KUCUK = EPOCH_BAS = EPOCH_INCE = 2

# Grafiklerin ortak görünümü
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})


# Şekli klasöre kaydeder, defterde gösterir
def kaydet(fig, ad):
    fig.savefig(FIG_DIR / ad, dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


# Tabloyu defterde biçimli, betikte düz metin olarak gösterir
def goster(tablo):
    if IN_NOTEBOOK:
        from IPython.display import display

        display(tablo)
    else:
        print(tablo.to_string())


# Ekran kartı (GPU) var mı? Yoksa eğitim çok yavaş olur
gpular = tf.config.list_physical_devices("GPU")
GPU_ADI = "yok (CPU)"
if gpular:
    try:
        GPU_ADI = tf.config.experimental.get_device_details(gpular[0]).get("device_name", "GPU")
    except Exception:
        GPU_ADI = "GPU"
print(f"Ortam: {'Colab' if IN_COLAB else 'yerel'} | TensorFlow {tf.__version__} | Keras {keras.__version__} | GPU: {GPU_ADI}")
if not gpular:
    print("UYARI: GPU yok, eğitim çok yavaş olur. Colab'da: Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU.")

# %% [markdown]
# ## 2) Veri ve bölme dosyası
# Veri yoksa UCI'dan indirilir (01 defterindekiyle aynı kod). `splits.csv` okunur.
#
# Sınıflar dengesiz olduğu için her sınıfa bir ağırlık verilir: az örnekli sınıfın hatası kayıp fonksiyonunda daha çok sayılır.
#
# Formül: ağırlık = eğitim görüntüsü sayısı / (sınıf sayısı × o sınıfın görüntü sayısı)

# %%
# Dosyayı parça parça indirir; büyük dosya tek seferde belleğe alınmaz
def indir(url, hedef):
    # Önce geçici ada yazılır: indirme yarıda kalırsa bozuk dosya gerçek sanılmaz
    gecici = hedef.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as yanit, open(gecici, "wb") as f:
        toplam = int(yanit.headers.get("Content-Length", 0))
        okunan, son = 0, 0
        while True:
            # Her seferinde 1 MB oku; veri bitince dur
            parca = yanit.read(1 << 20)
            if not parca:
                break
            f.write(parca)
            okunan += len(parca)
            # Her 100 MB'ta bir ilerlemeyi yaz
            if okunan - son >= 100 << 20:
                print(f"  {okunan / 1e6:,.0f} / {toplam / 1e6:,.0f} MB" if toplam else f"  {okunan / 1e6:,.0f} MB indi")
                son = okunan
    # İndirme bitti, dosyaya gerçek adını ver
    gecici.rename(hedef)


# Veri yoksa indir, kontrol et ve zip'i aç
if not DATA_DIR.exists():
    zip_yolu = DATA_ROOT / "realwaste.zip"
    if not zip_yolu.exists():
        print("RealWaste indiriliyor (yaklaşık 690 MB)...")
        indir(UCI_URL, zip_yolu)
    # Boyut tutmuyorsa dosya eksik inmiştir, dur
    assert zip_yolu.stat().st_size == ZIP_BOYUT, "Zip boyutu beklenenden farklı: indirme yarım kalmış olabilir."
    with zipfile.ZipFile(zip_yolu) as z:
        for ad in z.namelist():
            assert not ad.startswith(("/", "\\")) and ".." not in Path(ad).parts, f"Güvensiz yol: {ad}"
        z.extractall(DATA_ROOT)
    (DATA_ROOT / "realwaste-main").rename(DATA_ROOT / "realwaste")
    zip_yolu.unlink()

# Bölme dosyası 01 defterinden gelir; yoksa dur
if not SPLITS_YOLU.exists():
    raise FileNotFoundError(f"splits.csv yok: {SPLITS_YOLU}. Önce 01_veri_hazirlama defterini çalıştırın "
                            "ya da projedeki ciktilar/splits.csv dosyasını bu klasöre koyun.")
# Bölmeyi oku, listedeki her görüntünün diskte olduğunu doğrula
df = pd.read_csv(SPLITS_YOLU)
eksik = [d for d in df["dosya"] if not (DATA_DIR / d).exists()]
assert len(df) == 4752 and not eksik, f"splits.csv ile veri uyuşmuyor ({len(eksik)} dosya eksik)"
# Sınıf adlarını sayıya çevir (0-8)
SINIFLAR = sorted(df["sinif"].unique())
N_SINIF = len(SINIFLAR)
y_tum = df["sinif"].map({c: i for i, c in enumerate(SINIFLAR)}).to_numpy().astype(np.int64)
bolum = df["bolum"].to_numpy()
yollar = np.array([str(DATA_DIR / d) for d in df["dosya"]])
# Eğitim, doğrulama ve testteki görüntülerin sıra numaraları
IDX = {b: np.nonzero(bolum == b)[0] for b in ("train", "val", "test")}
print(f"Veri tamam: eğitim {len(IDX['train'])}, doğrulama {len(IDX['val'])}, test {len(IDX['test'])}")

# Az örnekli sınıfın hatası daha pahalı olsun: ağırlık = toplam / (9 × o sınıfın sayısı)
sayim = np.bincount(y_tum[IDX["train"]], minlength=N_SINIF)
SINIF_AGIRLIK = {i: float(len(IDX["train"]) / (N_SINIF * n)) for i, n in enumerate(sayim)}
goster(pd.DataFrame({"eğitim görüntüsü": sayim, "ağırlık": [round(SINIF_AGIRLIK[i], 3) for i in range(N_SINIF)]},
                    index=[TR[c] for c in SINIFLAR]))

# %% [markdown]
# ## 3) Veri hattı ve veri artırma
# Görüntüler bir kez okunup 224×224'e küçültülür ve bellekte tutulur. Küçültmede bilinear yöntem kullanılır, mobil uygulama da aynısını yapacak.
#
# **Veri artırma yalnız eğitim setine uygulanır**, her turda rastgele:
# - Yön: yatay ve dikey çevirme, 90°'lik döndürme. Yukarıdan çekilmiş atıkta yön önemsiz.
# - Ölçek: %80-100 arası rastgele kırpıp yeniden büyütme (yakınlaştırma).
# - Işık ve renk: parlaklık, kontrast, doygunluk ve renk tonu (beyaz dengesi). Bu son ikisi, zemin tonu kısa yoluna karşı.
#
# Doğrulama ve test görüntüleri hiç değiştirilmez.

# %%
# Görüntüyü okur ve 224×224'e küçültür
def oku_ve_kucult(yol, etiket):
    resim = tf.io.decode_jpeg(tf.io.read_file(yol), channels=3)
    # antialias: küçültürken komşu pikseller ortalanır, kenarlar kırılmaz
    resim = tf.image.resize(resim, (GORUNTU, GORUNTU), method="bilinear", antialias=True)
    # 0-255 arası tam sayı olarak sakla; etiket, sınıfın numarasıdır
    return tf.cast(tf.round(tf.clip_by_value(resim, 0.0, 255.0)), tf.uint8), etiket


# Veri artırma: eğitim fotoğrafını her turda biraz değiştirir, model ezberlemesin
def artir(resim):
    # Pikselleri 0-1 aralığına getir
    x = tf.cast(resim, tf.float32) / 255.0
    # Yön: yatay ve dikey çevir, 0/90/180/270 derece döndür
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.rot90(x, tf.random.uniform([], 0, 4, dtype=tf.int32))
    # Ölçek: kenarın %80-100'ü kadar bir kare kes, yeniden 224'e büyüt
    kenar = tf.cast(tf.round(GORUNTU * tf.random.uniform([], 0.80, 1.0)), tf.int32)
    x = tf.image.random_crop(x, tf.stack([kenar, kenar, 3]))
    x = tf.image.resize(x, (GORUNTU, GORUNTU), method="bilinear")
    # Işık ve renk: parlaklık, kontrast, doygunluk ve renk tonunu biraz oynat
    x = tf.image.random_brightness(x, 0.12)
    x = tf.image.random_contrast(x, 0.85, 1.15)
    x = tf.image.random_saturation(x, 0.8, 1.2)
    x = tf.image.random_hue(x, 0.03)
    # Taşan değerleri kes, 0-255 aralığına dön
    return tf.clip_by_value(x, 0.0, 1.0) * 255.0


# Üç setin görüntülerini hazırla; cache: bir kez okunur, sonra bellekten gelir
TEMEL = {b: (tf.data.Dataset.from_tensor_slices((yollar[IDX[b]], y_tum[IDX[b]]))
             .map(oku_ve_kucult, num_parallel_calls=tf.data.AUTOTUNE).cache()) for b in IDX}


# Modele verilecek veri akışı; artırma yalnız eğitimde açılır
def veri_seti(b, artirma=False):
    ds = TEMEL[b]
    # Eğitim görüntüleri her turda yeniden karıştırılır
    if b == "train":
        ds = ds.shuffle(len(IDX[b]), seed=SEED, reshuffle_each_iteration=True)
    # Artırma açıksa görüntüyü değiştir, kapalıysa olduğu gibi ver
    if artirma:
        ds = ds.map(lambda r, e: (artir(r), e), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda r, e: (tf.cast(r, tf.float32), e), num_parallel_calls=tf.data.AUTOTUNE)
    # 32'şerli gruplar (batch) hâlinde ver
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def diziye_al(b):
    """Bir bölümün bütün görüntülerini (uint8) ve etiketlerini sırasıyla numpy dizisine alır."""
    xs, ys = [], []
    for r, e in TEMEL[b].batch(256):
        xs.append(r.numpy())
        ys.append(e.numpy())
    return np.concatenate(xs), np.concatenate(ys)


# Doğrulama ve test görüntülerini belleğe al
t0 = time.time()
X_VAL, Y_VAL = diziye_al("val")
X_TEST, Y_TEST = diziye_al("test")
for _ in TEMEL["train"].batch(256):  # eğitim görüntülerini de belleğe al
    pass
# Etiketlerin sırası bölme dosyasıyla aynı mı?
assert (Y_VAL == y_tum[IDX["val"]]).all() and (Y_TEST == y_tum[IDX["test"]]).all()
print(f"Görüntüler okundu ve küçültüldü: {time.time() - t0:.0f} sn | doğrulama {X_VAL.shape}, test {X_TEST.shape}")

# Veri artırma örnekleri: bir eğitim görüntüsünün 7 rastgele hâli
ornek = oku_ve_kucult(yollar[IDX["train"][0]], 0)[0]
fig, axes = plt.subplots(1, 8, figsize=(16, 2.4))
axes[0].imshow(ornek.numpy())
axes[0].set_title("orijinal", fontsize=9)
for k in range(1, 8):
    axes[k].imshow(artir(ornek).numpy().astype(np.uint8))
    axes[k].set_title(f"artırma {k}", fontsize=9)
for ax in axes:
    ax.axis("off")
fig.suptitle("Veri artırma: aynı eğitim görüntüsünün rastgele hâlleri", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "03_veri_artirma_ornekleri.png")

# %% [markdown]
# ## 4) Modeller
# **Küçük CNN (sıfırdan):**
# - 4 blok: Conv(3×3) → BatchNorm → ReLU → MaxPool. Filtre sayısı 32, 64, 128, 256.
# - Ardından Global Average Pooling → Dropout(0,3) → Dense(9) → Softmax.
# - Konvolüsyonlarda L2 düzenlileştirme (1e-4) var.
#
# **MobileNetV2 (transfer learning):**
# - ImageNet ağırlıklarıyla gelen taban, üstüne Global Average Pooling → Dropout(0,3) → Dense(9) → Softmax.
# - İki aşamada eğitilir:
#   1. Taban donuk, yalnız yeni katmanlar öğrenir (öğrenme oranı 1e-3).
#   2. Tabanın son blokları açılıp çok küçük öğrenme oranıyla (1e-5) ince ayar yapılır. BatchNorm katmanları donuk kalır, ImageNet istatistikleri bozulmasın diye.
#
# İki modelde de:
# - Giriş 0-255 RGB. Ölçekleme modelin içinde: küçük CNN'de 0-1, MobileNetV2'de -1…1. Böylece mobil uygulama ham pikselleri verir, ön işleme uyuşmazlığı olmaz.
# - Son katman `logit` ve `olasilik` (softmax) diye ayrı. Grad-CAM logit üzerinden hesaplanır.

# %%
# Sıfırdan eğitilen küçük ağ: 4 blok, her blokta boyut yarıya iner
def kucuk_cnn():
    # Giriş: 224×224 piksel, 3 renk kanalı
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    # 0-255'i 0-1 aralığına getir
    x = layers.Rescaling(1 / 255.0, name="olcekle")(girdi)
    # Aynı bloğu 4 kez kur; filtre sayısı 32, 64, 128, 256 diye artar
    for i, filtre in enumerate((32, 64, 128, 256), 1):
        # Evrişim: 3×3 filtreler görüntüde gezip kenar ve doku arar. l2: ağırlıklar çok büyümesin
        x = layers.Conv2D(filtre, 3, padding="same", use_bias=False,
                          kernel_regularizer=keras.regularizers.l2(1e-4), name=f"konv{i}")(x)
        # BatchNorm: sayıları dengeler, eğitim hızlanır
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        # ReLU: negatif sayıları 0 yapar
        x = layers.ReLU(name=f"relu{i}")(x)
        # Havuzlama: her 2×2 bölgenin en büyüğünü al, boyut yarıya iner
        x = layers.MaxPooling2D(name=f"havuz{i}")(x)
    # Her kanalın ortalamasını al: 14×14×256'lık harita 256 sayıya iner
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    # Dropout: eğitimde sayıların %30'unu rastgele kapat, ezberi azaltır
    x = layers.Dropout(0.3, name="dropout")(x)
    # 9 sınıfın puanı; softmax bunları toplamı 1 olan olasılıklara çevirir
    logit = layers.Dense(N_SINIF, name="logit")(x)
    return keras.Model(girdi, layers.Softmax(name="olasilik")(logit), name="kucuk_cnn")


# ImageNet'te eğitilmiş hazır ağ ve üstüne 9 sınıflık yeni katman (transfer öğrenme)
def mobilenetv2():
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="olcekle")(girdi)  # 0-255 → -1…1
    # include_top=False: hazır ağın kendi sınıflandırma katmanı alınmaz
    taban = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x,
                                           input_shape=(GORUNTU, GORUNTU, 3))
    # Taban donuk: ilk aşamada ağırlıkları değişmez
    for katman in taban.layers:
        katman.trainable = False
    # Eklenen yeni katmanlar: ortalama, dropout, 9 puan, softmax
    x = layers.GlobalAveragePooling2D(name="gap")(taban.output)
    x = layers.Dropout(0.3, name="dropout")(x)
    logit = layers.Dense(N_SINIF, name="logit")(x)
    return keras.Model(girdi, layers.Softmax(name="olasilik")(logit), name="mobilenetv2")


# Hazır ağın üstüne eklenen katmanların adları
UST_KATMANLAR = ("gap", "dropout", "logit", "olasilik")


def ince_ayara_ac(model, baslangic=INCE_AYAR_BASLANGIC):
    """Tabanın `baslangic` katmanından sonrasını açar; BatchNorm katmanları donuk kalır."""
    acik = False
    # Başlangıç katmanına gelince kilidi aç; ondan öncekiler donuk kalır
    for katman in model.layers:
        if katman.name == baslangic:
            acik = True
        if katman.name in UST_KATMANLAR:
            katman.trainable = True
        else:
            katman.trainable = acik and not isinstance(katman, layers.BatchNormalization)


# Eğitim ayarları: optimize edici Adam, kayıp çapraz entropi, izlenen ölçüt doğruluk
def derle(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# Eğitimde değişebilen sayıların (ağırlıkların) adedi
def egitilebilir_parametre(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


# Modeli eğitir; her turun sonucunu ve toplam süreyi döndürür
def egit(model, artirma, epoch, sabir, lr_azalt=False):
    # Erken durdurma: doğrulama kaybı birkaç tur düşmezse dur, en iyi turun ağırlıklarına dön
    geri = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=sabir, restore_best_weights=True)]
    # İlerleme durunca öğrenme oranını yarıya indir
    if lr_azalt:
        geri.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                      patience=max(2, sabir // 2), min_lr=1e-6))
    t0 = time.time()
    # Eğitim burada: artırma açıksa yalnız eğitim setinde; az örnekli sınıfın hatası daha pahalı
    gecmis = model.fit(veri_seti("train", artirma), validation_data=veri_seti("val"), epochs=epoch,
                       class_weight=SINIF_AGIRLIK, callbacks=geri, verbose=2)
    return {k: [float(v) for v in degerler] for k, degerler in gecmis.history.items()}, time.time() - t0


def kayitli_ya_da_egit(ad, egitim_fonksiyonu):
    """Model Drive'da kayıtlıysa yükler, değilse eğitip kaydeder (defter yarıda kalırsa baştan eğitmemek için)."""
    if HIZLI_DENEME:
        ad = ad + "_hizli"
    model_yolu, bilgi_yolu = MODEL_DIR / f"{ad}.keras", MODEL_DIR / f"{ad}_bilgi.json"
    # Daha önce eğitildiyse kayıtlı modeli yükle
    if model_yolu.exists() and bilgi_yolu.exists() and not YENIDEN_EGIT:
        print(f"{ad}: kayıtlı model yükleniyor ({model_yolu.name})")
        return keras.models.load_model(str(model_yolu)), json.loads(bilgi_yolu.read_text(encoding="utf-8"))
    # Kayıtlı değilse eğit ve Drive'a kaydet
    model, bilgi = egitim_fonksiyonu()
    model.save(str(model_yolu))
    bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False), encoding="utf-8")
    print(f"{ad}: kaydedildi ({model_yolu.name})")
    return model, bilgi


# Ağların boyutu: kaç parametre var, kaçı eğitiliyor?
ornek_mn = mobilenetv2()
print(f"Küçük CNN: {kucuk_cnn().count_params():,} parametre")
print(f"MobileNetV2: {ornek_mn.count_params():,} parametre, 1. aşamada eğitilen {egitilebilir_parametre(ornek_mn):,}")
ince_ayara_ac(ornek_mn)
print(f"MobileNetV2 ince ayarda eğitilen: {egitilebilir_parametre(ornek_mn):,} parametre")
del ornek_mn

# %% [markdown]
# ## 5) Küçük CNN: veri artırmalı ve artırmasız
# Aynı ağ iki kez eğitilir: bir kez veri artırmayla, bir kez artırmasız.
#
# Ortak ayarlar:
# - Adam, öğrenme oranı 1e-3, sınıf ağırlıkları.
# - Doğrulama kaybı düşmezse öğrenme oranı yarıya iner.
# - 8 tur iyileşme olmazsa erken durdurma devreye girer ve en iyi turun ağırlıkları geri yüklenir.
#
# Eğrilerde eğitim ile doğrulama arasındaki açıklık aşırı öğrenmeyi gösterir.

# %%
# Küçük CNN'i artırmalı ya da artırmasız eğitecek fonksiyonu hazırlar
def kucuk_egitimi(artirma):
    def calistir():
        keras.utils.set_random_seed(SEED)
        model = kucuk_cnn()
        derle(model, LR_KUCUK)
        gecmis, sure = egit(model, artirma, EPOCH_KUCUK, SABIR_KUCUK, lr_azalt=True)
        return model, {"gecmis": gecmis, "sure_sn": sure, "artirma": artirma, "parametre": int(model.count_params())}
    return calistir


# Aynı ağ iki kez eğitilir; tek fark veri artırma
kucuk_artirmali, bilgi_kucuk_artirmali = kayitli_ya_da_egit("kucuk_cnn_artirmali", kucuk_egitimi(True))
kucuk_artirmasiz, bilgi_kucuk_artirmasiz = kayitli_ya_da_egit("kucuk_cnn_artirmasiz", kucuk_egitimi(False))


# Solda kayıp, sağda doğruluk; ikisinde de eğitim ve doğrulama çizgisi var
def egri_ciz(ax_kayip, ax_dogruluk, gecmis, baslik, ince_baslangic=None):
    tur = np.arange(1, len(gecmis["loss"]) + 1)
    ax_kayip.plot(tur, gecmis["loss"], label="eğitim")
    ax_kayip.plot(tur, gecmis["val_loss"], label="doğrulama")
    ax_dogruluk.plot(tur, gecmis["accuracy"], label="eğitim")
    ax_dogruluk.plot(tur, gecmis["val_accuracy"], label="doğrulama")
    for ax, ad in ((ax_kayip, "Kayıp"), (ax_dogruluk, "Doğruluk")):
        # İnce ayarın başladığı turu çizgiyle göster
        if ince_baslangic:
            ax.axvline(ince_baslangic + 0.5, color="gray", ls=":", lw=1)
            ax.text(ince_baslangic + 0.7, ax.get_ylim()[1], " ince ayar", va="top", fontsize=8, color="gray")
        ax.set_title(f"{baslik}: {ad.lower()}", fontsize=10)
        ax.set_xlabel("Tur (epoch)")
        ax.set_ylabel(ad)
        ax.legend(fontsize=8)
    ax_dogruluk.set_ylim(0, 1.02)


# Üst sıra artırmalı, alt sıra artırmasız
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
egri_ciz(axes[0][0], axes[0][1], bilgi_kucuk_artirmali["gecmis"], "Küçük CNN, artırmalı")
egri_ciz(axes[1][0], axes[1][1], bilgi_kucuk_artirmasiz["gecmis"], "Küçük CNN, artırmasız")
fig.suptitle("Veri artırma aşırı öğrenmeyi azaltıyor mu?", fontsize=12, fontweight="bold")
fig.tight_layout()
kaydet(fig, "03_egriler_kucuk_cnn.png")
# Seçilen turda eğitim ve doğrulama doğruluğu
for ad, b in (("artırmalı", bilgi_kucuk_artirmali), ("artırmasız", bilgi_kucuk_artirmasiz)):
    g = b["gecmis"]
    en_iyi = int(np.argmin(g["val_loss"]))
    print(f"Küçük CNN {ad}: {len(g['loss'])} tur, {b['sure_sn'] / 60:.1f} dk | en iyi turda eğitim doğruluğu "
          f"{g['accuracy'][en_iyi]:.3f}, doğrulama doğruluğu {g['val_accuracy'][en_iyi]:.3f}")

# %% [markdown]
# ## 6) MobileNetV2: iki aşamalı transfer learning
# 1. **Yalnız yeni katmanlar:** taban donuk, öğrenme oranı 1e-3, en fazla 15 tur.
# 2. **İnce ayar:** `block_13_expand` katmanından sonrası açılır, öğrenme oranı 1e-5, en fazla 25 tur.
#
# İki aşamada da veri artırma, sınıf ağırlıkları ve erken durdurma kullanılır.

# %%
# MobileNetV2'yi iki aşamada eğitir
def mobilenet_egitimi():
    keras.utils.set_random_seed(SEED)
    # 1. aşama: taban donuk, yalnız yeni katmanlar öğrenir
    model = mobilenetv2()
    derle(model, LR_BAS)
    gecmis1, sure1 = egit(model, True, EPOCH_BAS, SABIR_BAS)
    # 2. aşama (ince ayar): son bloklar açılır, çok küçük öğrenme oranıyla eğitilir
    ince_ayara_ac(model)
    derle(model, LR_INCE)
    gecmis2, sure2 = egit(model, True, EPOCH_INCE, SABIR_INCE)
    # İki aşamanın eğrilerini art arda ekle
    gecmis = {k: gecmis1[k] + gecmis2[k] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}
    return model, {"gecmis": gecmis, "asama1_tur": len(gecmis1["loss"]), "asama2_tur": len(gecmis2["loss"]),
                   "sure_sn": sure1 + sure2, "artirma": True, "parametre": int(model.count_params()),
                   "ince_ayar_parametre": egitilebilir_parametre(model)}


mobilenet, bilgi_mobilenet = kayitli_ya_da_egit("mobilenetv2", mobilenet_egitimi)

# Eğitim eğrileri: kayıp ve doğruluk
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
egri_ciz(axes[0], axes[1], bilgi_mobilenet["gecmis"], "MobileNetV2", ince_baslangic=bilgi_mobilenet["asama1_tur"])
fig.tight_layout()
kaydet(fig, "03_egriler_mobilenetv2.png")
print(f"MobileNetV2: 1. aşama {bilgi_mobilenet['asama1_tur']} tur, 2. aşama {bilgi_mobilenet['asama2_tur']} tur, "
      f"toplam {bilgi_mobilenet['sure_sn'] / 60:.1f} dk")

# %% [markdown]
# ## 7) Doğrulama seti sonuçları
# Modeller eğitim sırasında doğrulama setine bakarak durduruldu. Burada üç model doğrulama setinde karşılaştırılır. Test seti henüz kullanılmadı.

# %%
# Başarı ölçüleri
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve)

# Karşılaştırılacak üç model ve eğitim bilgileri
MODELLER = {"Küçük CNN (artırmasız)": kucuk_artirmasiz, "Küçük CNN (artırmalı)": kucuk_artirmali,
            "MobileNetV2": mobilenet}
BILGI = {"Küçük CNN (artırmasız)": bilgi_kucuk_artirmasiz, "Küçük CNN (artırmalı)": bilgi_kucuk_artirmali,
         "MobileNetV2": bilgi_mobilenet}


# Her görüntü için 9 sınıfın olasılığını verir
def olasiliklar(model, X):
    return model.predict(X.astype(np.float32), batch_size=64, verbose=0)


# Üç modeli doğrulama setinde ölç; test setine henüz bakılmıyor
dogrulama = {}
for ad, model in MODELLER.items():
    # En yüksek olasılıklı sınıf tahmindir
    tahmin = olasiliklar(model, X_VAL).argmax(1)
    dogrulama[ad] = {"dogruluk": float(accuracy_score(Y_VAL, tahmin)),
                     "macro_f1": float(f1_score(Y_VAL, tahmin, average="macro"))}
goster(pd.DataFrame(dogrulama).T.round(3).rename(columns={"dogruluk": "doğrulama doğruluğu",
                                                          "macro_f1": "doğrulama macro F1"}))

# %% [markdown]
# ## 8) Test seti: bir kez ölçüm ve karşılaştırma
# Üç derin model ve klasik yöntem (02 defterinden) test setinde karşılaştırılır.
#
# Ana model MobileNetV2 için ayrıca şunlar çıkarılır:
# - sınıf başına kesinlik, duyarlılık ve F1
# - karışıklık matrisi
# - ROC ve PR eğrileri (her sınıf için, bire karşı hepsi)
# - iki zemin türünde ayrı doğruluk
#
# Makaledeki sonuç (MobileNetV2 %88,15) rastgele bölmeyle alınmıştı. Bizim bölmemiz aynı nesnenin fotoğraflarını ayırdığı için daha zorlu.

# %%
# Test görüntülerini üç modelle çalıştır
TEST_OLASILIK = {ad: olasiliklar(model, X_TEST) for ad, model in MODELLER.items()}
zemin_test = df["zemin"].to_numpy()[IDX["test"]]
satirlar = []
klasik_yolu = OUT_DIR / "sonuclar_klasik.json"
# Klasik yöntemin sonucunu 02 defterinden al
if klasik_yolu.exists():
    klasik = json.loads(klasik_yolu.read_text(encoding="utf-8"))
    satirlar.append({"model": "Klasik: HOG + renk + SVM", "test doğruluğu": klasik["test"]["dogruluk"],
                     "test macro F1": klasik["test"]["macro_f1"],
                     "gri zemin doğruluğu": klasik["test"]["zemin_dogruluk"]["gri"],
                     "soğuk zemin doğruluğu": klasik["test"]["zemin_dogruluk"]["soguk"], "parametre": None})
# Derin modellerin sonuçları: doğruluk, macro F1, AUC ve zemine göre doğruluk
TEST_SONUC = {}
for ad, P in TEST_OLASILIK.items():
    tahmin = P.argmax(1)
    TEST_SONUC[ad] = {
        "dogruluk": float(accuracy_score(Y_TEST, tahmin)),
        "macro_f1": float(f1_score(Y_TEST, tahmin, average="macro")),
        "macro_auc": float(roc_auc_score(Y_TEST, P, multi_class="ovr", average="macro")),
        "zemin_dogruluk": {z: float(accuracy_score(Y_TEST[zemin_test == z], tahmin[zemin_test == z]))
                           for z in ("gri", "soguk")},
    }
    # Karşılaştırma tablosuna bir satır ekle
    satirlar.append({"model": ad, "test doğruluğu": TEST_SONUC[ad]["dogruluk"], "test macro F1": TEST_SONUC[ad]["macro_f1"],
                     "gri zemin doğruluğu": TEST_SONUC[ad]["zemin_dogruluk"]["gri"],
                     "soğuk zemin doğruluğu": TEST_SONUC[ad]["zemin_dogruluk"]["soguk"],
                     "parametre": BILGI[ad]["parametre"]})
# Hepsini tek tabloda topla ve kaydet
karsilastirma = pd.DataFrame(satirlar).set_index("model")
goster(karsilastirma.round(3))
karsilastirma.round(4).to_csv(OUT_DIR / "karsilastirma_tablosu.csv", encoding="utf-8")

# Grafik: modellerin test sonuçları yan yana
fig, ax = plt.subplots(figsize=(8, 0.6 * len(karsilastirma) + 1.4))
yer = np.arange(len(karsilastirma))
ax.barh(yer - 0.2, karsilastirma["test macro F1"], height=0.38, color="#2f7d4f", label="macro F1")
ax.barh(yer + 0.2, karsilastirma["test doğruluğu"], height=0.38, color="#9cc9ad", label="doğruluk")
for k, (f1, dog) in enumerate(zip(karsilastirma["test macro F1"], karsilastirma["test doğruluğu"])):
    ax.text(f1 + 0.005, k - 0.2, f"{f1:.3f}", va="center", fontsize=8)
    ax.text(dog + 0.005, k + 0.2, f"{dog:.3f}", va="center", fontsize=8)
# Noktalı çizgi: makaledeki MobileNetV2 sonucu (rastgele bölmeyle alınmış)
ax.axvline(0.8815, color="gray", ls=":", lw=1)
ax.text(0.8815, len(karsilastirma) - 0.4, " makale: MobileNetV2 %88,15\n (rastgele bölme)", fontsize=7.5, color="gray")
ax.set_yticks(yer)
ax.set_yticklabels(karsilastirma.index)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Test seti")
ax.set_title("Klasik yöntem ve derin modeller: test sonuçları")
ax.legend(loc="lower right", fontsize=8)
kaydet(fig, "03_karsilastirma.png")

# Sınıf başına F1: bütün modeller
f1_tablo = {}
if klasik_yolu.exists():
    f1_tablo["Klasik"] = [klasik["test"]["sinif"][TR[c]]["F1"] for c in SINIFLAR]
for ad, P in TEST_OLASILIK.items():
    f1_tablo[ad] = f1_score(Y_TEST, P.argmax(1), average=None, labels=range(N_SINIF))
sinif_f1 = pd.DataFrame(f1_tablo, index=[TR[c] for c in SINIFLAR]).round(3)
goster(sinif_f1)
sinif_f1.to_csv(OUT_DIR / "sinif_f1_karsilastirma.csv", encoding="utf-8")

# Ana model: sınıf raporu, karışıklık matrisi
P_MN = TEST_OLASILIK["MobileNetV2"]
tahmin_mn = P_MN.argmax(1)
k, d, f, n = precision_recall_fscore_support(Y_TEST, tahmin_mn, labels=range(N_SINIF), zero_division=0)
rapor_mn = pd.DataFrame({"kesinlik": k, "duyarlılık": d, "F1": f, "test görüntüsü": n},
                        index=[TR[c] for c in SINIFLAR]).round(3)
goster(rapor_mn)
rapor_mn.to_csv(OUT_DIR / "mobilenetv2_sinif_raporu.csv", encoding="utf-8")

# Karışıklık matrisi: satır gerçek sınıf, sütun tahmin
cm = confusion_matrix(Y_TEST, tahmin_mn, labels=range(N_SINIF), normalize="true")
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
# Hücrelere oranları yaz (çok küçükleri boş bırak)
for i in range(N_SINIF):
    for j in range(N_SINIF):
        if cm[i, j] >= 0.005:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if cm[i, j] > 0.5 else "black")
# Eksenlerde Türkçe sınıf adları
etiketler = [TR[c] for c in SINIFLAR]
ax.set_xticks(range(N_SINIF))
ax.set_xticklabels(etiketler, rotation=45, ha="right")
ax.set_yticks(range(N_SINIF))
ax.set_yticklabels(etiketler)
ax.set_xlabel("Tahmin edilen sınıf")
ax.set_ylabel("Gerçek sınıf")
ax.set_title(f"MobileNetV2, test seti (satıra göre normalize)\n"
             f"doğruluk {TEST_SONUC['MobileNetV2']['dogruluk']:.3f}, macro F1 {TEST_SONUC['MobileNetV2']['macro_f1']:.3f}")
fig.colorbar(im, ax=ax, fraction=0.046)
kaydet(fig, "03_karisiklik_mobilenetv2.png")

# ROC ve PR eğrileri (her sınıf, bire karşı hepsi)
Y1 = np.eye(N_SINIF)[Y_TEST]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
renkler = plt.cm.tab10(np.arange(N_SINIF))
# Her sınıf için iki eğri: ROC (yakalama ve yanlış alarm) ile PR (kesinlik ve duyarlılık)
for c in range(N_SINIF):
    fpr, tpr, _ = roc_curve(Y1[:, c], P_MN[:, c])
    kes, duy, _ = precision_recall_curve(Y1[:, c], P_MN[:, c])
    axes[0].plot(fpr, tpr, color=renkler[c], lw=1.3, label=f"{TR[SINIFLAR[c]]} (AUC {roc_auc_score(Y1[:, c], P_MN[:, c]):.3f})")
    axes[1].plot(duy, kes, color=renkler[c], lw=1.3, label=f"{TR[SINIFLAR[c]]} (AP {average_precision_score(Y1[:, c], P_MN[:, c]):.3f})")
# Noktalı köşegen: rastgele tahminin eğrisi
axes[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
axes[0].set_xlabel("Yanlış pozitif oranı")
axes[0].set_ylabel("Doğru pozitif oranı (duyarlılık)")
axes[0].set_title(f"ROC eğrileri, macro AUC {TEST_SONUC['MobileNetV2']['macro_auc']:.3f}")
axes[1].set_xlabel("Duyarlılık")
axes[1].set_ylabel("Kesinlik")
axes[1].set_title("Kesinlik-duyarlılık (PR) eğrileri")
for ax in axes:
    ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "lower left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
fig.suptitle("MobileNetV2, test seti", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "03_roc_pr_mobilenetv2.png")

# Güven eşiği: model emin değilse uygulama "tekrar çek" diyecek
# Güven: modelin seçtiği sınıfa verdiği olasılık
guven = P_MN.max(1)
esik_tablosu = []
for esik in (0.5, 0.6, 0.7, 0.8):
    ustu = guven >= esik
    esik_tablosu.append({"güven eşiği": esik, "eşiğin üstündeki tahmin oranı": float(ustu.mean()),
                         "üstündekilerin doğruluğu": float((tahmin_mn[ustu] == Y_TEST[ustu]).mean()),
                         "altındakilerin doğruluğu": float((tahmin_mn[~ustu] == Y_TEST[~ustu]).mean()) if (~ustu).any() else None})
esik_tablosu = pd.DataFrame(esik_tablosu)
goster(esik_tablosu.round(3))

# %% [markdown]
# ## 9) Örnek tahminler
# Test setinden 8 doğru ve 8 yanlış tahmin, modelin güven yüzdesiyle birlikte. Yanlışlar hata analizine ipucu verir: hangi sınıflar karışıyor, hangi koşullarda?

# %%
# Testten rastgele 8 doğru ve 8 yanlış tahmin seç
rng = np.random.default_rng(SEED)
dogru_i = rng.choice(np.nonzero(tahmin_mn == Y_TEST)[0], size=min(8, int((tahmin_mn == Y_TEST).sum())), replace=False)
yanlis_i = rng.choice(np.nonzero(tahmin_mn != Y_TEST)[0], size=min(8, int((tahmin_mn != Y_TEST).sum())), replace=False)
# Üst sıra doğrular, alt sıra yanlışlar; başlıkta gerçek sınıf, tahmin ve güven
fig, axes = plt.subplots(2, 8, figsize=(16, 5.6))
for r, (secim, renk) in enumerate(((dogru_i, "#2f7d4f"), (yanlis_i, "#b3261e"))):
    for k in range(8):
        ax = axes[r][k]
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= len(secim):
            ax.axis("off")
            continue
        # Görüntüyü, gerçek sınıfını, tahmini ve güveni göster
        i = secim[k]
        ax.imshow(X_TEST[i])
        ax.set_title(f"gerçek: {TR[SINIFLAR[Y_TEST[i]]]}\ntahmin: {TR[SINIFLAR[tahmin_mn[i]]]} (%{100 * guven[i]:.0f})",
                     fontsize=7.5, color=renk)
        for kenar in ax.spines.values():
            kenar.set_edgecolor(renk)
            kenar.set_linewidth(2)
fig.suptitle("MobileNetV2: test setinden doğru (üst) ve yanlış (alt) tahminler, parantezde güven",
             fontsize=11, fontweight="bold")
fig.subplots_adjust(top=0.84, bottom=0.02, left=0.01, right=0.99, hspace=0.45, wspace=0.08)
kaydet(fig, "03_ornek_tahminler_mobilenetv2.png")

# %% [markdown]
# ## 10) Grad-CAM: model görüntünün neresine bakıyor?
# Grad-CAM, tahmin edilen sınıfın puanının (logit) son konvolüsyon katmanına (`out_relu`, 7×7) göre gradyanını kullanır ve bir ısı haritası çıkarır. Kırmızı bölgeler kararı en çok etkileyen yerlerdir.
#
# Isı haritası nesnenin üstündeyse model doğru yere bakıyor demektir. Zemindeyse kısa yol öğrenmiş olabilir. 6 doğru ve 6 yanlış tahmin gösterilir.

# %%
# Ağın son evrişim haritasını ve sınıf puanlarını birlikte veren model
grad_model = keras.Model(mobilenet.inputs, [mobilenet.get_layer("out_relu").output, mobilenet.get_layer("logit").output])


# Modelin kararı görüntünün neresinden verdiğini ısı haritası olarak çıkarır
def grad_cam(resim, sinif=None):
    x = tf.convert_to_tensor(resim[None].astype(np.float32))
    # Haritayı ve tahmin edilen sınıfın puanını al
    with tf.GradientTape() as tape:
        konv, logit = grad_model(x, training=False)
        if sinif is None:
            sinif = int(tf.argmax(logit[0]))
        puan = logit[:, sinif]
    # Gradyan: haritanın her noktası biraz değişse puan ne kadar değişir?
    gradyan = tape.gradient(puan, konv)
    agirlik = tf.reduce_mean(gradyan, axis=(1, 2))                    # her kanalın önemi
    # Kanalları önemleriyle çarpıp topla, negatifleri at
    harita = tf.nn.relu(tf.reduce_sum(konv * agirlik[:, None, None, :], axis=-1))[0]
    # 0-1 arasına getir, 7×7'lik haritayı fotoğrafın boyutuna büyüt
    harita = harita / (tf.reduce_max(harita) + 1e-9)
    harita = tf.image.resize(harita[..., None], (GORUNTU, GORUNTU), method="bilinear")[..., 0]
    return harita.numpy(), sinif


# 6 doğru ve 6 yanlış tahminin ısı haritası
secim = list(dogru_i[:6]) + list(yanlis_i[:6])
fig, axes = plt.subplots(4, 6, figsize=(14, 10.2))
for k, i in enumerate(secim):
    r, c = divmod(k, 6)  # r=0: doğru tahminler, r=1: yanlış tahminler
    harita, sinif = grad_cam(X_TEST[i])
    # Üstte fotoğraf, altında ısı haritası bindirilmiş hâli
    ust, alt = axes[2 * r][c], axes[2 * r + 1][c]
    ust.imshow(X_TEST[i])
    ust.set_title(f"gerçek: {TR[SINIFLAR[Y_TEST[i]]]}", fontsize=8, color="#2f7d4f" if k < 6 else "#b3261e")
    alt.imshow(X_TEST[i])
    alt.imshow(harita, cmap="jet", alpha=0.45)
    alt.set_title(f"tahmin: {TR[SINIFLAR[sinif]]} (%{100 * guven[i]:.0f})", fontsize=8)
    for ax in (ust, alt):
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("Grad-CAM: üstteki iki sıra doğru, alttaki iki sıra yanlış tahminler", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "03_gradcam.png")

# %% [markdown]
# ## 11) Mobil için kayıt: TFLite
# Ana model TFLite'a iki biçimde çevrilir:
# - **float32:** tam hassasiyet.
# - **float16:** yaklaşık yarı boyut.
#
# Uygulamanın bilmesi gerekenler `model_bilgisi.json` dosyasına yazılır:
# - giriş boyutu 1×224×224×3, float32, 0-255 RGB
# - küçültme yöntemi
# - sınıf sırası (`labels.txt`)
#
# Son olarak aynı 100 test görüntüsünde Keras ve TFLite çıktıları karşılaştırılır. Dönüşüm sonucu bozmuş mu, buradan anlaşılır.

# %%
# Modeli telefonda çalışan TFLite biçimine çevirir
def tflite_cevir(model, yarim=False):
    klasor = tempfile.mkdtemp(prefix="savedmodel_")
    model.export(klasor)  # TensorFlow SavedModel
    # Önce TensorFlow'un kayıt biçimi, oradan TFLite
    donusturucu = tf.lite.TFLiteConverter.from_saved_model(klasor)
    # float16: her ağırlık 32 yerine 16 bit yer tutar, dosya yarıya iner
    if yarim:
        donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
        donusturucu.target_spec.supported_types = [tf.float16]
    return donusturucu.convert()


# TFLite dosyasını çalıştıran yorumlayıcı
try:
    Yorumlayici = tf.lite.Interpreter
except AttributeError:  # yeni TensorFlow sürümlerinde yorumlayıcı ayrı pakette (LiteRT)
    import subprocess

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ai-edge-litert"], check=True)
    from ai_edge_litert.interpreter import Interpreter as Yorumlayici


# TFLite modelini görüntülerde çalıştırır, süresini de ölçer
def tflite_tahmin(model_bayt, X):
    yorum = Yorumlayici(model_content=model_bayt)
    yorum.allocate_tensors()
    giris, cikis = yorum.get_input_details()[0], yorum.get_output_details()[0]
    sonuc, sureler = [], []
    # Telefondaki gibi görüntüleri tek tek ver
    for resim in X:
        t0 = time.perf_counter()
        yorum.set_tensor(giris["index"], resim[None].astype(np.float32))
        yorum.invoke()
        sonuc.append(yorum.get_tensor(cikis["index"])[0].copy())
        sureler.append(1000 * (time.perf_counter() - t0))
    return np.array(sonuc), float(np.median(sureler)), giris, cikis


# Çeviri sonucu bozmuş mu? 100 test görüntüsünde Keras ile karşılaştır
X_KONTROL, keras_P = X_TEST[:100], P_MN[:100]
TFLITE = {}
for ad, yarim in (("float32", False), ("float16", True)):
    bayt = tflite_cevir(mobilenet, yarim)
    (MOBIL_DIR / f"mobilenetv2_{ad}.tflite").write_bytes(bayt)
    P_lite, sure_ms, giris, cikis = tflite_tahmin(bayt, X_KONTROL)
    TFLITE[ad] = {"boyut_mb": len(bayt) / 1e6, "tahmin_ms_cpu": sure_ms,
                  "keras_ile_ayni_sinif": float((P_lite.argmax(1) == keras_P.argmax(1)).mean()),
                  "en_buyuk_olasilik_farki": float(np.abs(P_lite - keras_P).max()),
                  "giris": {"boyut": [int(v) for v in giris["shape"]], "tur": str(np.dtype(giris["dtype"]))},
                  "cikis": {"boyut": [int(v) for v in cikis["shape"]], "tur": str(np.dtype(cikis["dtype"]))}}
goster(pd.DataFrame(TFLITE).T[["boyut_mb", "tahmin_ms_cpu", "keras_ile_ayni_sinif", "en_buyuk_olasilik_farki"]].round(4))

# Sınıf sırası: modelin 9 çıktısından hangisi hangi sınıf?
(MOBIL_DIR / "labels.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
# Modelin kimliği: giriş ve çıkış biçimi, sınıflar, kutu renkleri ve güven eşiği
model_bilgisi = {
    "model": "MobileNetV2 (ImageNet ön eğitimli, RealWaste ile ince ayar)",
    "dosyalar": {"float32": "mobilenetv2_float32.tflite", "float16": "mobilenetv2_float16.tflite", "etiketler": "labels.txt"},
    "giris": {"boyut": [1, GORUNTU, GORUNTU, 3], "tur": "float32", "deger_araligi": "0-255, RGB sırası",
              "kucultme": "bilinear (eğitimde antialias açık)",
              "normalizasyon": "modelin içinde (x / 127.5 - 1). Uygulama ek normalizasyon yapmaz."},
    "cikis": {"boyut": [1, N_SINIF], "anlam": "softmax olasılıkları, labels.txt sırasıyla"},
    "siniflar": [{"ad": c, "tr": TR[c], "kutu": KUTU[c]} for c in SINIFLAR],
    "onerilen_guven_esigi": 0.6,
}
(MOBIL_DIR / "model_bilgisi.json").write_text(json.dumps(model_bilgisi, ensure_ascii=False, indent=2), encoding="utf-8")
print("Mobil dosyalar:", sorted(p.name for p in MOBIL_DIR.iterdir()))

# %% [markdown]
# ## 12) Sonuçları kaydet

# %%
# Ayarları ve bütün sonuçları tek dosyada sakla
sonuc = {
    "tarih": time.strftime("%Y-%m-%d %H:%M"),
    "ortam": "colab" if IN_COLAB else "yerel",
    "donanim": GPU_ADI,
    "surumler": {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__,
                 "numpy": np.__version__},
    # Eğitim ayarları
    "ayarlar": {"goruntu": GORUNTU, "batch": BATCH, "kucuk_cnn": {"epoch_ust": EPOCH_KUCUK, "sabir": SABIR_KUCUK, "lr": LR_KUCUK},
                "mobilenetv2": {"asama1": {"epoch_ust": EPOCH_BAS, "sabir": SABIR_BAS, "lr": LR_BAS},
                                "asama2": {"epoch_ust": EPOCH_INCE, "sabir": SABIR_INCE, "lr": LR_INCE,
                                           "baslangic_katmani": INCE_AYAR_BASLANGIC}},
                "sinif_agirligi": {SINIFLAR[i]: w for i, w in SINIF_AGIRLIK.items()}, "hizli_deneme": HIZLI_DENEME},
    # Eğitim süreleri ve tur sayıları
    "egitim": {ad: {k: v for k, v in b.items() if k != "gecmis"} | {"tur": len(b["gecmis"]["loss"])}
               for ad, b in BILGI.items()},
    "dogrulama": dogrulama,
    "test": TEST_SONUC,
    "mobilenetv2_sinif": rapor_mn.to_dict(orient="index"),
    "guven_esigi": esik_tablosu.to_dict(orient="records"),
    "tflite": TFLITE,
}
# Dosyaya yaz
(OUT_DIR / "sonuclar_derin.json").write_text(
    json.dumps(sonuc, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
    encoding="utf-8")
print("Kaydedildi:", OUT_DIR / "sonuclar_derin.json")
for ad, s in TEST_SONUC.items():
    print(f"TEST {ad}: doğruluk {s['dogruluk']:.3f} | macro F1 {s['macro_f1']:.3f} | macro AUC {s['macro_auc']:.3f}")
