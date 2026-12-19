# %% [markdown]
# # 04 · Model karşılaştırması ve hibrit modeller
#
# Problem ve veri aynı: RealWaste, 9 sınıf, 01 defterindeki grup bazlı bölme. Bu defterde farklı modeller **aynı koşullarda** yarıştırılır ve en iyisi seçilir:
#
# **Tek modeller** (hepsi ImageNet ağırlıklarıyla, aynı iki aşamalı eğitimle):
#
# | Model | Ailesi | Parametre (yaklaşık) |
# |---|---|---|
# | MobileNetV2 | hafif, mobil için | 2,3 M |
# | MobileNetV3Large | hafif, mobil için, daha yeni | 3,0 M |
# | EfficientNetV2B0 | ölçeklenmiş verimli ağ | 6,0 M |
# | DenseNet121 | yoğun bağlantılı (makalede en iyilerden) | 7,0 M |
# | ConvNeXtTiny | modern CNN, en büyüğü | 27,8 M |
#
# **Hibrit modeller:**
# - **CNN + SVM:** En iyi CNN'in son katmanından önceki öznitelikleri (derin öznitelikler) çıkarılır, üzerine SVM kurulur. Bir varyantında bu öznitelikler 02 defterindeki HOG ve renk histogramıyla birleştirilir (derin + klasik).
# - **Topluluk (ensemble):** En iyi 2 ve en iyi 3 modelin olasılıklarının ortalaması alınır.
#
# **Seçim kuralı:** Kazanan, doğrulama setinde macro F1'i en yüksek olan modeldir. Test seti seçimde kullanılmaz, yalnız sonuçları raporlamak için bir kez kullanılır. Kazanan telefona konabiliyorsa TFLite'a çevrilir ve `ciktilar/mobil/` dosyalarının yerine geçer.
#
# **Colab'da çalıştırma:**
# - Çalışma zamanı türü GPU olmalı. Defter açılınca T4 seçilir.
# - Tümünü çalıştır. T4'te yaklaşık 70-90 dakika sürer.
# - Her model eğitilir eğitilmez Drive'a kaydedilir. Defter yarıda kalırsa tekrar çalıştırınca eğitilmiş modeller yeniden eğitilmez, kaldığı yerden devam eder.

# %%
# 1) Ayarlar
# Standart kütüphaneler
import json
import os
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
# scikit-learn: başarı ölçüleri, ölçekleme ve hibrit model için SVM
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Tohum sabit: ağlar her çalıştırmada aynı rastgele sayılarla başlar
SEED = 42
keras.utils.set_random_seed(SEED)

YENIDEN_EGIT = False   # True: kayıtlı modeller olsa bile yeniden eğit
HIZLI_DENEME = False   # True: her model 1+1 tur eğitilir (yalnız kodun çalıştığını denemek için)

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
OZ_DIR = OUT_DIR / "klasik_oznitelikler"   # 02 defterinin HOG ve renk öznitelikleri (derin + klasik hibrit için)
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
# Atığın atılacağı kutunun rengi
KUTU = {
    "Cardboard": "Mavi", "Paper": "Mavi", "Plastic": "Sarı", "Glass": "Yeşil", "Metal": "Gri",
    "Food Organics": "Kahverengi", "Vegetation": "Kahverengi", "Textile Trash": "Pembe",
    "Miscellaneous Trash": "Koyu gri",
}

# Modelin giriş boyutu ve aynı anda verilen görüntü sayısı (batch)
GORUNTU = 224
BATCH = 32
# Bütün modeller için aynı eğitim tarifi (adil karşılaştırma)
TARIF = {"epoch_bas": 20, "sabir_bas": 4, "lr_bas": 1e-3,      # 1. aşama: taban donuk, yalnız yeni katmanlar
         "acik_oran": 0.30,                                    # 2. aşama: tabanın son %30'u açılır (BatchNorm hariç)
         "epoch_ince": 25, "sabir_ince": 5, "lr_ince": 1e-4}   # 2. aşama öğrenme oranı; ilerleme durunca yarıya iner
# Ön işleme: "mobilenet" = x/127.5-1, "torch" = x/255 sonra ImageNet ortalama/std, "icinde" = modelin kendi içinde
ADAYLAR = {
    "MobileNetV2": {"sinif": "MobileNetV2", "on_isleme": "mobilenet", "ek": {}},
    "MobileNetV3Large": {"sinif": "MobileNetV3Large", "on_isleme": "icinde", "ek": {"include_preprocessing": True}},
    "EfficientNetV2B0": {"sinif": "EfficientNetV2B0", "on_isleme": "icinde", "ek": {"include_preprocessing": True}},
    "DenseNet121": {"sinif": "DenseNet121", "on_isleme": "torch", "ek": {}},
    "ConvNeXtTiny": {"sinif": "ConvNeXtTiny", "on_isleme": "icinde", "ek": {"include_preprocessing": True}},
}
# Deneme kipinde yalnız 1+1 tur: amaç kodun çalıştığını görmek
if HIZLI_DENEME:
    TARIF.update(epoch_bas=1, epoch_ince=1)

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
    print("UYARI: GPU yok, eğitim çok yavaş olur. Colab'da: Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU.")

# %% [markdown]
# ## 2) Veri ve bölme dosyası
# 01 defterindeki `splits.csv` kullanılır. Bütün modeller aynı eğitim, doğrulama ve test görüntülerini görür.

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
    raise FileNotFoundError(f"splits.csv yok: {SPLITS_YOLU}. Önce 01_veri_hazirlama defterini çalıştırın.")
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
# Az örnekli sınıfın hatası daha pahalı olsun: ağırlık = toplam / (9 × o sınıfın sayısı)
sayim = np.bincount(y_tum[IDX["train"]], minlength=N_SINIF)
SINIF_AGIRLIK = {i: float(len(IDX["train"]) / (N_SINIF * n)) for i, n in enumerate(sayim)}
print(f"Veri tamam: eğitim {len(IDX['train'])}, doğrulama {len(IDX['val'])}, test {len(IDX['test'])}")

# %% [markdown]
# ## 3) Veri hattı
# 03 defteriyle aynı: görüntüler bir kez okunup 224×224'e küçültülür, veri artırma yalnız eğitimde uygulanır (yön, ölçek, parlaklık, kontrast, renk).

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


# Bir setin bütün görüntülerini ve etiketlerini belleğe alır
def diziye_al(b):
    xs, ys = [], []
    for r, e in TEMEL[b].batch(256):
        xs.append(r.numpy())
        ys.append(e.numpy())
    return np.concatenate(xs), np.concatenate(ys)


# Üç seti de belleğe al (SVM için eğitim görüntüleri de gerekiyor)
t0 = time.time()
X_TRAIN, Y_TRAIN = diziye_al("train")
X_VAL, Y_VAL = diziye_al("val")
X_TEST, Y_TEST = diziye_al("test")
# Etiketlerin sırası bölme dosyasıyla aynı mı?
assert (Y_TRAIN == y_tum[IDX["train"]]).all() and (Y_VAL == y_tum[IDX["val"]]).all() and (Y_TEST == y_tum[IDX["test"]]).all()
print(f"Görüntüler okundu ve küçültüldü: {time.time() - t0:.0f} sn")

# %% [markdown]
# ## 4) Modeller ve eğitim tarifi
# Her model aynı yapıyla kurulur:
# - ImageNet ağırlıklı taban, üstüne Global Average Pooling → Dropout(0,3) → Dense(9) → Softmax.
# - Ön işleme modelin içinde. Uygulama hepsine aynı ham 0-255 RGB görüntüyü verir.
# - Taban `training=False` ile çağrılır, BatchNorm katmanları hep çıkarım modunda kalır.
#
# **Eğitim tarifi (hepsi için aynı):**
# 1. **1. aşama:** taban donuk, yalnız yeni katmanlar öğrenir. Öğrenme oranı 1e-3, en fazla 20 tur, 4 tur sabır.
# 2. **2. aşama (ince ayar):** tabanın son %30'u açılır (BatchNorm hariç). Öğrenme oranı 1e-4, ilerleme durunca yarıya iner. En fazla 25 tur, 5 tur sabır.
#
# Her iki aşamada da veri artırma, sınıf ağırlıkları ve erken durdurma (en iyi tur geri yüklenir) kullanılır.

# %%
# Hazır ağın üstüne eklenen katmanların adları
UST_KATMANLAR = ("ust_gap", "ust_dropout", "logit", "olasilik")


# Hazır ağı alır, üstüne 9 sınıflık yeni katmanı ekler (transfer öğrenme)
def model_kur(ad, agirlik="imagenet"):
    bilgi = ADAYLAR[ad]
    # Giriş: 224×224 piksel, 3 renk kanalı, 0-255 arası değerler
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    x = girdi
    # Her ağ farklı aralıkta sayı bekler; bu dönüşüm modelin içine konur
    if bilgi["on_isleme"] == "mobilenet":
        x = layers.Rescaling(1 / 127.5, offset=-1.0, name="olcekle")(x)
    elif bilgi["on_isleme"] == "torch":
        x = layers.Rescaling(1 / 255.0, name="olcekle")(x)
        x = layers.Normalization(mean=[0.485, 0.456, 0.406], variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
                                 name="normalize")(x)
    # Hazır ağ: ImageNet'te öğrendiği ağırlıklarla gelir, kendi sınıflandırma katmanı alınmaz
    taban = getattr(keras.applications, bilgi["sinif"])(include_top=False, weights=agirlik,
                                                        input_shape=(GORUNTU, GORUNTU, 3), **bilgi["ek"])
    # Taban donuk: ağırlıkları şimdilik değişmez
    taban.trainable = False
    # training=False: ağın içindeki BatchNorm değerleri ImageNet'teki gibi kalır
    y = taban(x, training=False)
    # Her kanalın ortalamasını al: harita tek satır sayıya iner
    y = layers.GlobalAveragePooling2D(name="ust_gap")(y)
    # Dropout: eğitimde sayıların %30'unu rastgele kapat, ezberi azaltır
    y = layers.Dropout(0.3, name="ust_dropout")(y)
    # 9 sınıfın puanı; softmax bunları toplamı 1 olan olasılıklara çevirir
    logit = layers.Dense(N_SINIF, name="logit")(y)
    return keras.Model(girdi, layers.Softmax(name="olasilik")(logit), name=ad), taban


# İkinci aşama için ağın yalnız son kısmını öğrenmeye açar
def ince_ayara_ac(taban, oran):
    taban.trainable = True
    # Örnek: oran 0,30 ise ilk %70'in bittiği katman
    kesim = int(len(taban.layers) * (1 - oran))
    # Kesimden sonrakiler öğrenir, BatchNorm katmanları donuk kalır
    for i, katman in enumerate(taban.layers):
        katman.trainable = i >= kesim and not isinstance(katman, layers.BatchNormalization)


# Eğitim ayarları: optimize edici Adam, kayıp çapraz entropi, izlenen ölçüt doğruluk
def derle(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# Eğitimde değişebilen sayıların (ağırlıkların) adedi
def egitilebilir_parametre(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


# Modeli eğitir; her turun sonucunu ve toplam süreyi döndürür
def egit(model, epoch, sabir, lr_azalt=False):
    # Erken durdurma: doğrulama kaybı birkaç tur düşmezse dur, en iyi turun ağırlıklarına dön
    geri = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=sabir, restore_best_weights=True)]
    # İlerleme durunca öğrenme oranını yarıya indir
    if lr_azalt:
        geri.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6))
    t0 = time.time()
    # Eğitim burada: artırma yalnız eğitim setinde, az örnekli sınıfın hatası daha pahalı
    gecmis = model.fit(veri_seti("train", artirma=True), validation_data=veri_seti("val"), epochs=epoch,
                       class_weight=SINIF_AGIRLIK, callbacks=geri, verbose=2)
    # Her turun kaybı ve doğruluğu; eğriler bunlardan çizilir
    return {k: [float(v) for v in degerler] for k, degerler in gecmis.history.items()}, time.time() - t0


# Bir ağı iki aşamada eğitir
def aday_egit(ad):
    # Her ağ aynı tohumla başlar, karşılaştırma adil olur
    keras.utils.set_random_seed(SEED)
    model, taban = model_kur(ad)
    # 1. aşama: taban donuk, yalnız yeni katman öğrenir (öğrenme oranı 0,001)
    derle(model, TARIF["lr_bas"])
    g1, s1 = egit(model, TARIF["epoch_bas"], TARIF["sabir_bas"])
    # 2. aşama (ince ayar): ağın son %30'u açılır, öğrenme oranı 0,0001'e iner
    ince_ayara_ac(taban, TARIF["acik_oran"])
    derle(model, TARIF["lr_ince"])
    acik = egitilebilir_parametre(model)
    g2, s2 = egit(model, TARIF["epoch_ince"], TARIF["sabir_ince"], lr_azalt=True)
    # İki aşamanın eğrilerini art arda ekle
    gecmis = {k: g1[k] + g2[k] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}
    return model, {"gecmis": gecmis, "asama1_tur": len(g1["loss"]), "asama2_tur": len(g2["loss"]),
                   "sure_sn": s1 + s2, "parametre": int(model.count_params()), "ince_ayar_parametre": acik}


def kayitli_ya_da_egit(ad):
    """Ağırlıklar Drive'da kayıtlıysa yükler (yeniden eğitmez), değilse eğitip kaydeder."""
    on_ek = "aday_" + ad + ("_hizli" if HIZLI_DENEME else "")
    agirlik_yolu, bilgi_yolu = MODEL_DIR / f"{on_ek}.weights.h5", MODEL_DIR / f"{on_ek}_bilgi.json"
    # Daha önce eğitildiyse yalnız ağırlıkları yükle
    if agirlik_yolu.exists() and bilgi_yolu.exists() and not YENIDEN_EGIT:
        model, _ = model_kur(ad, agirlik=None)
        model.load_weights(str(agirlik_yolu))
        print(f"{ad}: kayıtlı ağırlıklar yüklendi")
        return model, json.loads(bilgi_yolu.read_text(encoding="utf-8"))
    # Kayıtlı değilse eğit ve Drive'a kaydet
    print(f"===== {ad} eğitiliyor =====")
    model, bilgi = aday_egit(ad)
    model.save_weights(str(agirlik_yolu))
    bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False), encoding="utf-8")
    print(f"{ad}: {bilgi['asama1_tur']}+{bilgi['asama2_tur']} tur, {bilgi['sure_sn'] / 60:.1f} dk, kaydedildi")
    return model, bilgi

# %% [markdown]
# ## 5) Tek modelleri eğit
# Hafif modellerden ağır modellere doğru eğitilir. Defter yarıda kalırsa en azından hafif modeller kaydedilmiş olur.
#
# Karşılaştırmaya 03 defterindeki ilk MobileNetV2 de ("MobileNetV2 (03)") referans olarak eklenir. O model daha kısa eğitilmişti.

# %%
# Beş hazır ağı sırayla eğit
MODEL, BILGI = {}, {}
for ad in ADAYLAR:
    MODEL[ad], BILGI[ad] = kayitli_ya_da_egit(ad)

# 03 defterindeki ilk MobileNetV2'yi de karşılaştırmaya ekle
REF_YOLU = MODEL_DIR / "mobilenetv2.keras"
if REF_YOLU.exists() and not HIZLI_DENEME:
    MODEL["MobileNetV2 (03)"] = keras.models.load_model(str(REF_YOLU))
    BILGI["MobileNetV2 (03)"] = json.loads((MODEL_DIR / "mobilenetv2_bilgi.json").read_text(encoding="utf-8"))
    print("Referans: 03 defterindeki MobileNetV2 yüklendi")

# Beş ağın doğrulama eğrileri: doğruluk ve kayıp
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
# Her ağ için bir çizgi
for ad in ADAYLAR:
    g = BILGI[ad]["gecmis"]
    tur = np.arange(1, len(g["val_accuracy"]) + 1)
    axes[0].plot(tur, g["val_accuracy"], label=ad)
    axes[1].plot(tur, g["val_loss"], label=ad)
axes[0].set_title("Doğrulama doğruluğu (her modelin iki aşaması art arda)")
axes[0].set_ylabel("Doğruluk")
axes[1].set_title("Doğrulama kaybı")
axes[1].set_ylabel("Kayıp")
for ax in axes:
    ax.set_xlabel("Tur (epoch)")
    ax.legend(fontsize=8)
fig.tight_layout()
kaydet(fig, "04_egriler.png")

# %% [markdown]
# ## 6) Doğrulama seti: tek modeller ve topluluklar
# Her modelin doğrulama setindeki olasılıkları hesaplanır. Topluluklar (ensemble), doğrulama macro F1'e göre en iyi 2 ve en iyi 3 tek modelin olasılıklarının ortalamasıdır.

# %%
# Her görüntü için 9 sınıfın olasılığını verir
def olasilik(model, X):
    return model.predict(X.astype(np.float32), batch_size=32, verbose=0)


# Doğruluk ve macro F1'i (9 sınıfın F1 ortalaması) hesaplar
def olc(y, P=None, tahmin=None):
    # En yüksek olasılıklı sınıf tahmindir
    tahmin = P.argmax(1) if tahmin is None else tahmin
    return {"dogruluk": float(accuracy_score(y, tahmin)), "macro_f1": float(f1_score(y, tahmin, average="macro"))}


# Bütün ağları doğrulama setinde çalıştır, macro F1'e göre sırala
VAL_P = {ad: olasilik(m, X_VAL) for ad, m in MODEL.items()}
TEKLER = list(VAL_P)
SIRA = sorted(TEKLER, key=lambda a: -olc(Y_VAL, VAL_P[a])["macro_f1"])
# Topluluk: en iyi 2 ve en iyi 3 ağın olasılıklarının ortalaması
TOPLULUK = {}
for k in (2, 3):
    if len(SIRA) >= k:
        TOPLULUK[f"Topluluk: {' + '.join(SIRA[:k])}"] = SIRA[:k]
for ad, uyeler in TOPLULUK.items():
    VAL_P[ad] = np.mean([VAL_P[u] for u in uyeler], axis=0)
# Tek ağların ve toplulukların doğrulama sonuçları
VAL_SONUC = {ad: olc(Y_VAL, P) for ad, P in VAL_P.items()}
goster(pd.DataFrame(VAL_SONUC).T.sort_values("macro_f1", ascending=False).round(4))

# %% [markdown]
# ## 7) Hibrit: CNN öznitelikleri + SVM
# Tek modeller arasında doğrulamada en iyi olan CNN'in son katmanından önceki öznitelikleri (Global Average Pooling çıkışı) bütün görüntüler için çıkarılır. Üzerine SVM kurulur (RBF çekirdek, sınıf ağırlıklı, `C` doğrulama setinde seçilir).
#
# İki varyant var:
# - **CNN + SVM:** yalnız derin öznitelikler.
# - **CNN + HOG + renk + SVM:** derin öznitelikler 02 defterindeki klasik özniteliklerle (HOG ve HSV renk histogramı) birleştirilir. Her blok standartlaştırılıp boyutunun kareköküne bölünür, böylece üç blok eşit ağırlıkla girer.

# %%
# Hibritte, doğrulamada birinci olan ağ kullanılır
EN_IYI_TEK = SIRA[0]


# Ağın son katmanından önceki sayıları verir: görüntünün özeti
def oznitelik_cikar(model, X):
    gap = "ust_gap" if any(k.name == "ust_gap" for k in model.layers) else "gap"
    cikarici = keras.Model(model.inputs, model.get_layer(gap).output)
    return cikarici.predict(X.astype(np.float32), batch_size=32, verbose=0)


# Üç setin derin özniteliklerini çıkar
t0 = time.time()
DERIN = {b: oznitelik_cikar(MODEL[EN_IYI_TEK], X) for b, X in (("train", X_TRAIN), ("val", X_VAL), ("test", X_TEST))}
print(f"{EN_IYI_TEK} öznitelikleri: {DERIN['train'].shape[1]} boyut, {time.time() - t0:.0f} sn")

# İki hibrit: yalnız derin öznitelik ya da derin + HOG + renk
bloklar = {"CNN + SVM": ["derin"]}
klasik_yol = OZ_DIR / "oznitelik_yok.npz"
if klasik_yol.exists():
    kayit = np.load(klasik_yol, allow_pickle=False)
    if list(kayit["dosya"]) == list(df["dosya"]):
        KLASIK = {"hog": kayit["hog"], "renk": kayit["renk"]}
        bloklar["CNN + HOG + renk + SVM"] = ["derin", "hog", "renk"]
    else:
        print("Klasik öznitelik dosyası bu bölmeyle uyuşmuyor, derin + klasik hibrit atlandı.")
else:
    print("02 defterinin öznitelik önbelleği yok, derin + klasik hibrit atlandı.")


# Öznitelik bloklarını ölçekleyip yan yana koyar
def blok_matrisi(adlar):
    sonuc = {}
    for b in ("train", "val", "test"):
        parcalar = []
        for ad in adlar:
            X_tum = DERIN if ad == "derin" else {bb: KLASIK[ad][IDX[bb]] for bb in IDX}
            # Ölçekleme yalnız eğitim setinden öğrenilir, sızıntı olmaz
            olcek = StandardScaler().fit(X_tum["train"])
            parcalar.append(olcek.transform(X_tum[b]) / np.sqrt(X_tum[b].shape[1]))
        sonuc[b] = np.hstack(parcalar).astype(np.float32)
    return sonuc


# SVM'i üç C değeriyle eğit, doğrulamada en iyisini al
HIBRIT = {}
for ad, adlar in bloklar.items():
    M = blok_matrisi(adlar)
    en_iyi = None
    for C in (1, 3, 10):
        svm = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced").fit(M["train"], Y_TRAIN)
        f1 = f1_score(Y_VAL, svm.predict(M["val"]), average="macro")
        # Eşitlikte küçük C kalır: daha basit model
        if en_iyi is None or f1 > en_iyi[0] + 1e-9:
            en_iyi = (f1, C, svm)
    f1, C, svm = en_iyi
    HIBRIT[f"Hibrit: {EN_IYI_TEK} öznitelik + {ad.split(' + ', 1)[1]}"] = {
        "C": C, "val_tahmin": svm.predict(M["val"]), "test_tahmin": svm.predict(M["test"])}
    print(f"{ad}: C={C}, doğrulama macro F1 {f1:.4f}")
# Hibritleri de doğrulama tablosuna ekle
for ad, h in HIBRIT.items():
    VAL_SONUC[ad] = olc(Y_VAL, tahmin=h["val_tahmin"])

# %% [markdown]
# ## 8) Kazananı seç (doğrulama setine göre)
# Bütün adaylar doğrulama macro F1'e göre sıralanır.
#
# Telefona konacak model, tek modeller ve topluluklar arasından seçilir, çünkü bunlar tek bir TFLite dosyasına çevrilebilir. SVM'li hibritler kazanırsa bu ayrıca belirtilir: telefonda çalışması için SVM'in de uygulamaya taşınması gerekir.

# %%
# Bütün modelleri doğrulama macro F1'ine göre sırala
sirali = sorted(VAL_SONUC, key=lambda a: -VAL_SONUC[a]["macro_f1"])
# Telefona tek TFLite dosyası olarak konabilenler: tek ağlar ve topluluklar
TASINABILIR = [a for a in sirali if a in TEKLER or a in TOPLULUK]
# Bunların birincisi uygulamaya gider; genel birinci ayrıca yazılır
SECILEN = TASINABILIR[0]
EN_IYI_GENEL = sirali[0]
print("Doğrulama sıralaması (macro F1):")
for k, a in enumerate(sirali, 1):
    print(f"  {k}. {a}: macro F1 {VAL_SONUC[a]['macro_f1']:.4f}, doğruluk {VAL_SONUC[a]['dogruluk']:.4f}")
print(f"\nTelefona konacak model: {SECILEN}")
if EN_IYI_GENEL != SECILEN:
    print(f"Not: genel birinci {EN_IYI_GENEL}. SVM'li hibrit telefona taşınmak için ek iş ister.")

# %% [markdown]
# ## 9) Test seti: bir kez ölçüm
# Bütün adaylar test setinde ölçülür. Seçim zaten doğrulama setine göre yapıldı, test sonuçları yalnız raporlanır. Klasik yöntem (02) karşılaştırma için tabloya eklenir.

# %%
# Seçim bitti; test başarısı ilk kez burada ölçülüyor
TEST_P = {ad: olasilik(m, X_TEST) for ad, m in MODEL.items()}
for ad, uyeler in TOPLULUK.items():
    TEST_P[ad] = np.mean([TEST_P[u] for u in uyeler], axis=0)
# Her test görüntüsünün zemin tonu (gri ya da soğuk)
zemin_test = df["zemin"].to_numpy()[IDX["test"]]
TEST_SONUC = {}
# Her model için doğruluk, macro F1, AUC ve zemine göre doğruluk
for ad in sirali:
    tahmin = HIBRIT[ad]["test_tahmin"] if ad in HIBRIT else TEST_P[ad].argmax(1)
    s = olc(Y_TEST, tahmin=tahmin)
    s["macro_auc"] = float(roc_auc_score(Y_TEST, TEST_P[ad], multi_class="ovr", average="macro")) if ad in TEST_P else None
    s["zemin_dogruluk"] = {z: float(accuracy_score(Y_TEST[zemin_test == z], tahmin[zemin_test == z])) for z in ("gri", "soguk")}
    TEST_SONUC[ad] = s


# Modelin büyüklüğü: öğrenilen sayıların adedi
def parametre_sayisi(ad):
    if ad in MODEL:
        return int(MODEL[ad].count_params())
    if ad in TOPLULUK:
        return int(sum(MODEL[u].count_params() for u in TOPLULUK[ad]))
    return int(MODEL[EN_IYI_TEK].count_params())  # hibrit: CNN + SVM (SVM ayrıca)


# Doğrulama ve test sonuçlarını tek tabloda topla
satirlar = []
for ad in sirali:
    p = parametre_sayisi(ad)
    satirlar.append({"model": ad, "doğrulama macro F1": VAL_SONUC[ad]["macro_f1"], "doğrulama doğruluğu": VAL_SONUC[ad]["dogruluk"],
                     "test macro F1": TEST_SONUC[ad]["macro_f1"], "test doğruluğu": TEST_SONUC[ad]["dogruluk"],
                     "test macro AUC": TEST_SONUC[ad]["macro_auc"], "parametre (M)": p / 1e6,
                     "tahmini float16 boyutu (MB)": 2 * p / 1e6})
# Karşılaştırma için 02 defterindeki klasik yöntem
klasik_json = OUT_DIR / "sonuclar_klasik.json"
if klasik_json.exists():
    kj = json.loads(klasik_json.read_text(encoding="utf-8"))
    satirlar.append({"model": "Klasik: HOG + renk + SVM (02)", "doğrulama macro F1": kj["deney3_C"][str(kj["ayarlar"]["C"])]["dogrulama_macro_f1"],
                     "doğrulama doğruluğu": kj["deney3_C"][str(kj["ayarlar"]["C"])]["dogrulama_dogruluk"],
                     "test macro F1": kj["test"]["macro_f1"], "test doğruluğu": kj["test"]["dogruluk"],
                     "test macro AUC": None, "parametre (M)": None, "tahmini float16 boyutu (MB)": None})
TABLO = pd.DataFrame(satirlar).set_index("model")
goster(TABLO.round(4))
TABLO.round(4).to_csv(OUT_DIR / "model_karsilastirma.csv", encoding="utf-8")

# Grafik: doğrulama ve test macro F1'i yan yana
fig, ax = plt.subplots(figsize=(9, 0.48 * len(TABLO) + 1.4))
yer = np.arange(len(TABLO))
ax.barh(yer - 0.2, TABLO["doğrulama macro F1"], height=0.38, color="#9cc9ad", label="doğrulama macro F1")
ax.barh(yer + 0.2, TABLO["test macro F1"], height=0.38, color="#2f7d4f", label="test macro F1")
for k, (v, t) in enumerate(zip(TABLO["doğrulama macro F1"], TABLO["test macro F1"])):
    ax.text(v + 0.004, k - 0.2, f"{v:.3f}", va="center", fontsize=7.5)
    ax.text(t + 0.004, k + 0.2, f"{t:.3f}", va="center", fontsize=7.5)
ax.set_yticks(yer)
# Yıldızlı satır: telefona konacak model
ax.set_yticklabels([("★ " if a == SECILEN else "") + a for a in TABLO.index], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Macro F1")
ax.set_title("Model karşılaştırması (doğrulamaya göre sıralı, ★ = telefona konacak model)")
ax.legend(loc="lower right", fontsize=8)
kaydet(fig, "04_karsilastirma.png")

# %% [markdown]
# ## 10) Kazanan modelin ayrıntıları
# Sınıf başına sonuçlar, karışıklık matrisi, güven eşiği ve örnek tahminler kazanan model için çıkarılır.

# %%
# Seçilen modelin test olasılıkları, tahminleri ve güveni
P_SEC = TEST_P[SECILEN]
tahmin_sec = P_SEC.argmax(1)
guven = P_SEC.max(1)
# Sınıf başına kesinlik, duyarlılık ve F1
k, d, f, n = precision_recall_fscore_support(Y_TEST, tahmin_sec, labels=range(N_SINIF), zero_division=0)
rapor = pd.DataFrame({"kesinlik": k, "duyarlılık": d, "F1": f, "test görüntüsü": n}, index=[TR[c] for c in SINIFLAR]).round(3)
goster(rapor)
rapor.to_csv(OUT_DIR / "kazanan_sinif_raporu.csv", encoding="utf-8")

# Karışıklık matrisi: satır gerçek sınıf, sütun tahmin
cm = confusion_matrix(Y_TEST, tahmin_sec, labels=range(N_SINIF), normalize="true")
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
# Hücrelere oranları yaz (çok küçükleri boş bırak)
for i in range(N_SINIF):
    for j in range(N_SINIF):
        if cm[i, j] >= 0.005:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if cm[i, j] > 0.5 else "black")
# Eksenlerde Türkçe sınıf adları
etiketler = [TR[c] for c in SINIFLAR]
ax.set_xticks(range(N_SINIF))
ax.set_xticklabels(etiketler, rotation=45, ha="right")
ax.set_yticks(range(N_SINIF))
ax.set_yticklabels(etiketler)
ax.set_xlabel("Tahmin edilen sınıf")
ax.set_ylabel("Gerçek sınıf")
ax.set_title(f"{SECILEN}\ntest: doğruluk {TEST_SONUC[SECILEN]['dogruluk']:.3f}, macro F1 {TEST_SONUC[SECILEN]['macro_f1']:.3f}",
             fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.046)
kaydet(fig, "04_karisiklik_kazanan.png")

# ROC ve PR eğrileri: her sınıf için "bu sınıf mı, değil mi?"
Y1 = np.eye(N_SINIF)[Y_TEST]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
renkler = plt.cm.tab10(np.arange(N_SINIF))
# Her sınıf için iki eğri: ROC (yakalama ve yanlış alarm) ile PR (kesinlik ve duyarlılık)
for c in range(N_SINIF):
    fpr, tpr, _ = roc_curve(Y1[:, c], P_SEC[:, c])
    kes, duy, _ = precision_recall_curve(Y1[:, c], P_SEC[:, c])
    axes[0].plot(fpr, tpr, color=renkler[c], lw=1.3, label=f"{TR[SINIFLAR[c]]} (AUC {roc_auc_score(Y1[:, c], P_SEC[:, c]):.3f})")
    axes[1].plot(duy, kes, color=renkler[c], lw=1.3, label=f"{TR[SINIFLAR[c]]} (AP {average_precision_score(Y1[:, c], P_SEC[:, c]):.3f})")
# Noktalı köşegen: rastgele tahminin eğrisi
axes[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
axes[0].set_xlabel("Yanlış pozitif oranı")
axes[0].set_ylabel("Doğru pozitif oranı (duyarlılık)")
axes[0].set_title(f"ROC eğrileri, macro AUC {TEST_SONUC[SECILEN]['macro_auc']:.3f}")
axes[1].set_xlabel("Duyarlılık")
axes[1].set_ylabel("Kesinlik")
axes[1].set_title("Kesinlik-duyarlılık (PR) eğrileri")
for ax, yer_ in zip(axes, ("lower right", "lower left")):
    ax.legend(fontsize=7, loc=yer_)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
fig.suptitle(f"{SECILEN}, test seti", fontsize=10, fontweight="bold")
fig.tight_layout()
kaydet(fig, "04_roc_pr_kazanan.png")

# Güven eşiği: eşik yükseldikçe kaç tahmin kalıyor, kalanların kaçı doğru?
esik_tablosu = []
for esik in (0.5, 0.6, 0.7, 0.8):
    ustu = guven >= esik
    esik_tablosu.append({"güven eşiği": esik, "eşiğin üstündeki tahmin oranı": float(ustu.mean()),
                         "üstündekilerin doğruluğu": float((tahmin_sec[ustu] == Y_TEST[ustu]).mean()) if ustu.any() else None,
                         "altındakilerin doğruluğu": float((tahmin_sec[~ustu] == Y_TEST[~ustu]).mean()) if (~ustu).any() else None})
esik_tablosu = pd.DataFrame(esik_tablosu)
goster(esik_tablosu.round(3))

# Testten rastgele 8 doğru ve 8 yanlış tahmin göster
rng = np.random.default_rng(SEED)
dogru_i = rng.choice(np.nonzero(tahmin_sec == Y_TEST)[0], size=min(8, int((tahmin_sec == Y_TEST).sum())), replace=False)
yanlis_i = rng.choice(np.nonzero(tahmin_sec != Y_TEST)[0], size=min(8, int((tahmin_sec != Y_TEST).sum())), replace=False)
fig, axes = plt.subplots(2, 8, figsize=(16, 5.6))
for r, (secim, renk) in enumerate(((dogru_i, "#2f7d4f"), (yanlis_i, "#b3261e"))):
    for j in range(8):
        ax = axes[r][j]
        ax.set_xticks([])
        ax.set_yticks([])
        if j >= len(secim):
            ax.axis("off")
            continue
        # Görüntüyü, gerçek sınıfını, tahmini ve güveni göster
        i = secim[j]
        ax.imshow(X_TEST[i])
        ax.set_title(f"gerçek: {TR[SINIFLAR[Y_TEST[i]]]}\ntahmin: {TR[SINIFLAR[tahmin_sec[i]]]} (%{100 * guven[i]:.0f})",
                     fontsize=7.5, color=renk)
        for kenar in ax.spines.values():
            kenar.set_edgecolor(renk)
            kenar.set_linewidth(2)
fig.suptitle(f"{SECILEN}: test setinden doğru (üst) ve yanlış (alt) tahminler, parantezde güven", fontsize=10, fontweight="bold")
fig.subplots_adjust(top=0.84, bottom=0.02, left=0.01, right=0.99, hspace=0.45, wspace=0.08)
kaydet(fig, "04_ornek_tahminler_kazanan.png")

# %% [markdown]
# ## 11) Grad-CAM: kazanan model nereye bakıyor?
# Kazanan bir topluluksa, topluluğun doğrulamada en iyi üyesi için çizilir. Isı haritası, tabanın son öznitelik haritasından (Global Average Pooling'den hemen önce) hesaplanır.

# %%
# Seçilen bir topluluksa ısı haritası en iyi üyesi için çizilir
gc_model_adi = TOPLULUK[SECILEN][0] if SECILEN in TOPLULUK else SECILEN
gc_model = MODEL[gc_model_adi]
gap_adi = "ust_gap" if any(k.name == "ust_gap" for k in gc_model.layers) else "gap"
# Ağın son öznitelik haritasını ve sınıf puanlarını birlikte veren model
grad_model = keras.Model(gc_model.inputs, [gc_model.get_layer(gap_adi).input, gc_model.get_layer("logit").output])


# Modelin kararı görüntünün neresinden verdiğini ısı haritası olarak çıkarır
def grad_cam(resim):
    x = tf.convert_to_tensor(resim[None].astype(np.float32))
    # Haritayı ve tahmin edilen sınıfın puanını al
    with tf.GradientTape() as tape:
        konv, logit = grad_model(x, training=False)
        sinif = int(tf.argmax(logit[0]))
        puan = logit[:, sinif]
    # Gradyan: haritanın her noktası biraz değişse puan ne kadar değişir?
    gradyan = tape.gradient(puan, konv)
    # Her kanalın önemi: gradyanların ortalaması
    agirlik = tf.reduce_mean(gradyan, axis=(1, 2))
    # Kanalları önemleriyle çarpıp topla, negatifleri at
    harita = tf.nn.relu(tf.reduce_sum(konv * agirlik[:, None, None, :], axis=-1))[0]
    # 0-1 arasına getir, 7×7'lik haritayı fotoğrafın boyutuna büyüt
    harita = harita / (tf.reduce_max(harita) + 1e-9)
    return tf.image.resize(harita[..., None], (GORUNTU, GORUNTU), method="bilinear")[..., 0].numpy(), sinif


# 6 doğru ve 6 yanlış tahminin ısı haritası
secim = list(dogru_i[:6]) + list(yanlis_i[:6])
fig, axes = plt.subplots(4, 6, figsize=(14, 10.2))
for j, i in enumerate(secim):
    r, c = divmod(j, 6)
    harita, sinif = grad_cam(X_TEST[i])
    # Üstte fotoğraf, altında ısı haritası bindirilmiş hâli
    ust, alt = axes[2 * r][c], axes[2 * r + 1][c]
    ust.imshow(X_TEST[i])
    ust.set_title(f"gerçek: {TR[SINIFLAR[Y_TEST[i]]]}", fontsize=8, color="#2f7d4f" if j < 6 else "#b3261e")
    alt.imshow(X_TEST[i])
    alt.imshow(harita, cmap="jet", alpha=0.45)
    alt.set_title(f"{gc_model_adi}: {TR[SINIFLAR[sinif]]}", fontsize=7.5)
    for ax in (ust, alt):
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("Grad-CAM: üstteki iki sıra doğru, alttaki iki sıra yanlış tahminler (kazanan model)", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "04_gradcam_kazanan.png")

# %% [markdown]
# ## 12) Kazananı TFLite'a çevir
# Kazanan tek bir modelse doğrudan çevrilir. Bir topluluksa, üyeleri aynı girdiyi alıp olasılıkların ortalamasını veren tek bir modelde birleştirilir.
#
# Bütün üyelerde ön işleme modelin içinde olduğu için uygulama yine ham 0-255 RGB 224×224 görüntü verir. Keras ve TFLite çıktıları 100 test görüntüsünde karşılaştırılır.

# %%
# İki ağı tek modelde birleştir: aynı görüntü ikisine girer, olasılıkların ortalaması çıkar
if SECILEN in TOPLULUK:
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    cikti = layers.Average(name="ortalama")([MODEL[u](girdi) for u in TOPLULUK[SECILEN]])
    MOBIL_MODEL = keras.Model(girdi, cikti, name="topluluk")
else:
    MOBIL_MODEL = MODEL[SECILEN]
# Birleşik model, ayrı ayrı hesaplanan sonuçla aynı mı?
fark = np.abs(MOBIL_MODEL.predict(X_TEST[:16].astype(np.float32), verbose=0) - P_SEC[:16]).max()
assert fark < 1e-3, f"Mobil model ile seçilen modelin çıktıları uyuşmuyor ({fark})"


# Modeli telefonda çalışan TFLite biçimine çevirir
def tflite_cevir(model, yarim=False):
    klasor = tempfile.mkdtemp(prefix="savedmodel_")
    model.export(klasor)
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
except AttributeError:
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
    return np.array(sonuc), float(np.median(sureler))


# Çeviri sonucu bozmuş mu? 100 test görüntüsünde Keras ile karşılaştır
X_KONTROL, keras_P = X_TEST[:100], P_SEC[:100]
TFLITE = {}
for tur, yarim in (("float32", False), ("float16", True)):
    bayt = tflite_cevir(MOBIL_MODEL, yarim)
    (MOBIL_DIR / f"model_{tur}.tflite").write_bytes(bayt)
    P_lite, sure_ms = tflite_tahmin(bayt, X_KONTROL)
    TFLITE[tur] = {"boyut_mb": len(bayt) / 1e6, "tahmin_ms_cpu": sure_ms,
                   "keras_ile_ayni_sinif": float((P_lite.argmax(1) == keras_P.argmax(1)).mean()),
                   "en_buyuk_olasilik_farki": float(np.abs(P_lite - keras_P).max())}
goster(pd.DataFrame(TFLITE).T.round(4))

# Sınıf sırası: modelin 9 çıktısından hangisi hangi sınıf?
(MOBIL_DIR / "labels.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
# 0,6 eşiğinde kaç tahmin kalıyor, kaçı doğru?
esik_06 = esik_tablosu.set_index("güven eşiği").loc[0.6]
# Modelin kimliği: giriş ve çıkış biçimi, sınıflar, kutu renkleri ve güven eşiği
model_bilgisi = {
    "model": SECILEN,
    "secim": "doğrulama macro F1'e göre (04_model_karsilastirma)",
    "test": {"dogruluk": TEST_SONUC[SECILEN]["dogruluk"], "macro_f1": TEST_SONUC[SECILEN]["macro_f1"]},
    "dosyalar": {"float32": "model_float32.tflite", "float16": "model_float16.tflite", "etiketler": "labels.txt"},
    "giris": {"boyut": [1, GORUNTU, GORUNTU, 3], "tur": "float32", "deger_araligi": "0-255, RGB sırası",
              "kucultme": "bilinear (eğitimde antialias açık)", "normalizasyon": "modelin içinde, uygulama ek işlem yapmaz"},
    "cikis": {"boyut": [1, N_SINIF], "anlam": "softmax olasılıkları, labels.txt sırasıyla"},
    "siniflar": [{"ad": c, "tr": TR[c], "kutu": KUTU[c]} for c in SINIFLAR],
    "onerilen_guven_esigi": 0.6,
    "guven_esigi_0_6": {"kapsam": float(esik_06["eşiğin üstündeki tahmin oranı"]),
                        "ustundekilerin_dogrulugu": None if pd.isna(esik_06["üstündekilerin doğruluğu"])
                        else float(esik_06["üstündekilerin doğruluğu"])},
}
(MOBIL_DIR / "model_bilgisi.json").write_text(json.dumps(model_bilgisi, ensure_ascii=False, indent=2), encoding="utf-8")
for eski in ("mobilenetv2_float32.tflite", "mobilenetv2_float16.tflite"):  # 03'ün eski dosyaları karışmasın
    (MOBIL_DIR / eski).unlink(missing_ok=True)
print("Mobil dosyalar:", sorted(p.name for p in MOBIL_DIR.iterdir()))

# %% [markdown]
# ## 13) Sonuçları kaydet

# %%
# Ayarları ve bütün sonuçları tek dosyada sakla
sonuc = {
    "tarih": time.strftime("%Y-%m-%d %H:%M"),
    "ortam": "colab" if IN_COLAB else "yerel",
    "donanim": GPU_ADI,
    "surumler": {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__,
                 "numpy": np.__version__},
    "tarif": TARIF,
    "adaylar": {ad: {k: v for k, v in b.items() if k != "gecmis"} | {"tur": len(b["gecmis"]["loss"])}
                for ad, b in BILGI.items()},
    "topluluklar": TOPLULUK,
    "hibritler": {ad: {"C": h["C"], "oznitelik_modeli": EN_IYI_TEK} for ad, h in HIBRIT.items()},
    # Modelin neye göre seçildiği ve sıralama
    "secim": {"olcut": "doğrulama macro F1 (test setine bakılmadan)", "dogrulama_siralamasi": sirali,
              "telefona_konacak": SECILEN, "genel_birinci": EN_IYI_GENEL},
    # Doğrulama ve test sonuçları
    "dogrulama": VAL_SONUC,
    "test": TEST_SONUC,
    "kazanan_sinif": rapor.to_dict(orient="index"),
    "guven_esigi": esik_tablosu.to_dict(orient="records"),
    "tflite": TFLITE,
}
# Dosyaya yaz
(OUT_DIR / "sonuclar_karsilastirma.json").write_text(
    json.dumps(sonuc, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
    encoding="utf-8")
print("Kaydedildi:", OUT_DIR / "sonuclar_karsilastirma.json")
print(f"KAZANAN: {SECILEN} | test doğruluk {TEST_SONUC[SECILEN]['dogruluk']:.4f} | test macro F1 {TEST_SONUC[SECILEN]['macro_f1']:.4f}")
for ad in sirali:
    print(f"  {ad}: doğrulama F1 {VAL_SONUC[ad]['macro_f1']:.4f} | test doğruluk {TEST_SONUC[ad]['dogruluk']:.4f} | test F1 {TEST_SONUC[ad]['macro_f1']:.4f}")
