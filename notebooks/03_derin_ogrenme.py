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
import json
import os
import random
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    get_ipython  # noqa: F821  (yalnız Jupyter/Colab'da tanımlı)
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
IN_COLAB = "google.colab" in sys.modules

import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve)

SEED = 42
keras.utils.set_random_seed(SEED)  # python, numpy ve tensorflow tohumları

YENIDEN_EGIT = False   # True: kayıtlı modeller olsa bile yeniden eğit
HIZLI_DENEME = False   # True: her model 2 tur eğitilir (yalnız kodun çalıştığını denemek için)

DRIVE_KULLAN = True
if IN_COLAB:
    DATA_ROOT = Path("/content/data")
    OUT_DIR = Path("/content/ciktilar")
    if DRIVE_KULLAN:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT_DIR = Path("/content/drive/MyDrive/DersProje/ciktilar")
else:
    if "__file__" in globals():
        ROOT = Path(__file__).resolve().parents[1]
    else:
        ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_ROOT = ROOT / "data"
    OUT_DIR = ROOT / "ciktilar"

DATA_DIR = DATA_ROOT / "realwaste" / "RealWaste"
FIG_DIR = OUT_DIR / "sekiller"
MODEL_DIR = OUT_DIR / "modeller"
MOBIL_DIR = OUT_DIR / "mobil"
for d in (DATA_ROOT, OUT_DIR, FIG_DIR, MODEL_DIR, MOBIL_DIR):
    d.mkdir(parents=True, exist_ok=True)
SPLITS_YOLU = OUT_DIR / "splits.csv"

UCI_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
ZIP_BOYUT = 688_545_323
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
# MobileNetV2 iki ayarla eğitilir. Hangisinin kullanılacağına doğrulama setine bakılarak karar verilir (test setine değil).
# 1. aşama: yalnız yeni katmanlar; 2. aşama: tabanın "ince_bas" katmanından sonrası açılıp ince ayar.
# Not: daha uzun eğitim ve daha güçlü ince ayar, diğer modellerle birlikte 04_model_karsilastirma defterinde denenir.
MN_AYARLAR = {
    "v1": {"epoch_bas": 15, "sabir_bas": 4, "lr_bas": 1e-3, "ince_bas": "block_13_expand",
           "epoch_ince": 25, "sabir_ince": 5, "lr_ince": 1e-5, "lr_azalt": False},
}
MN_DOSYA = {"v1": "mobilenetv2"}  # Drive'daki kayıt adı
if HIZLI_DENEME:
    EPOCH_KUCUK = 2
    for _ayar in MN_AYARLAR.values():
        _ayar["epoch_bas"] = _ayar["epoch_ince"] = 2

plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})


def kaydet(fig, ad):
    fig.savefig(FIG_DIR / ad, dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


def goster(tablo):
    if IN_NOTEBOOK:
        from IPython.display import display

        display(tablo)
    else:
        print(tablo.to_string())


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
def indir(url, hedef):
    gecici = hedef.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as yanit, open(gecici, "wb") as f:
        toplam = int(yanit.headers.get("Content-Length", 0))
        okunan, son = 0, 0
        while True:
            parca = yanit.read(1 << 20)
            if not parca:
                break
            f.write(parca)
            okunan += len(parca)
            if okunan - son >= 100 << 20:
                print(f"  {okunan / 1e6:,.0f} / {toplam / 1e6:,.0f} MB" if toplam else f"  {okunan / 1e6:,.0f} MB indi")
                son = okunan
    gecici.rename(hedef)


if not DATA_DIR.exists():
    zip_yolu = DATA_ROOT / "realwaste.zip"
    if not zip_yolu.exists():
        print("RealWaste indiriliyor (yaklaşık 690 MB)...")
        indir(UCI_URL, zip_yolu)
    assert zip_yolu.stat().st_size == ZIP_BOYUT, "Zip boyutu beklenenden farklı: indirme yarım kalmış olabilir."
    with zipfile.ZipFile(zip_yolu) as z:
        for ad in z.namelist():
            assert not ad.startswith(("/", "\\")) and ".." not in Path(ad).parts, f"Güvensiz yol: {ad}"
        z.extractall(DATA_ROOT)
    (DATA_ROOT / "realwaste-main").rename(DATA_ROOT / "realwaste")
    zip_yolu.unlink()

if not SPLITS_YOLU.exists():
    raise FileNotFoundError(f"splits.csv yok: {SPLITS_YOLU}. Önce 01_veri_hazirlama defterini çalıştırın "
                            "ya da projedeki ciktilar/splits.csv dosyasını bu klasöre koyun.")
df = pd.read_csv(SPLITS_YOLU)
eksik = [d for d in df["dosya"] if not (DATA_DIR / d).exists()]
assert len(df) == 4752 and not eksik, f"splits.csv ile veri uyuşmuyor ({len(eksik)} dosya eksik)"
SINIFLAR = sorted(df["sinif"].unique())
N_SINIF = len(SINIFLAR)
y_tum = df["sinif"].map({c: i for i, c in enumerate(SINIFLAR)}).to_numpy().astype(np.int64)
bolum = df["bolum"].to_numpy()
yollar = np.array([str(DATA_DIR / d) for d in df["dosya"]])
IDX = {b: np.nonzero(bolum == b)[0] for b in ("train", "val", "test")}
print(f"Veri tamam: eğitim {len(IDX['train'])}, doğrulama {len(IDX['val'])}, test {len(IDX['test'])}")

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
def oku_ve_kucult(yol, etiket):
    resim = tf.io.decode_jpeg(tf.io.read_file(yol), channels=3)
    resim = tf.image.resize(resim, (GORUNTU, GORUNTU), method="bilinear", antialias=True)
    return tf.cast(tf.round(tf.clip_by_value(resim, 0.0, 255.0)), tf.uint8), etiket


def artir(resim):
    x = tf.cast(resim, tf.float32) / 255.0
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.rot90(x, tf.random.uniform([], 0, 4, dtype=tf.int32))
    kenar = tf.cast(tf.round(GORUNTU * tf.random.uniform([], 0.80, 1.0)), tf.int32)
    x = tf.image.random_crop(x, tf.stack([kenar, kenar, 3]))
    x = tf.image.resize(x, (GORUNTU, GORUNTU), method="bilinear")
    x = tf.image.random_brightness(x, 0.12)
    x = tf.image.random_contrast(x, 0.85, 1.15)
    x = tf.image.random_saturation(x, 0.8, 1.2)
    x = tf.image.random_hue(x, 0.03)
    return tf.clip_by_value(x, 0.0, 1.0) * 255.0


TEMEL = {b: (tf.data.Dataset.from_tensor_slices((yollar[IDX[b]], y_tum[IDX[b]]))
             .map(oku_ve_kucult, num_parallel_calls=tf.data.AUTOTUNE).cache()) for b in IDX}


def veri_seti(b, artirma=False):
    ds = TEMEL[b]
    if b == "train":
        ds = ds.shuffle(len(IDX[b]), seed=SEED, reshuffle_each_iteration=True)
    if artirma:
        ds = ds.map(lambda r, e: (artir(r), e), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda r, e: (tf.cast(r, tf.float32), e), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def diziye_al(b):
    """Bir bölümün bütün görüntülerini (uint8) ve etiketlerini sırasıyla numpy dizisine alır."""
    xs, ys = [], []
    for r, e in TEMEL[b].batch(256):
        xs.append(r.numpy())
        ys.append(e.numpy())
    return np.concatenate(xs), np.concatenate(ys)


t0 = time.time()
X_VAL, Y_VAL = diziye_al("val")
X_TEST, Y_TEST = diziye_al("test")
for _ in TEMEL["train"].batch(256):  # eğitim görüntülerini de belleğe al
    pass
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
def kucuk_cnn():
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    x = layers.Rescaling(1 / 255.0, name="olcekle")(girdi)
    for i, filtre in enumerate((32, 64, 128, 256), 1):
        x = layers.Conv2D(filtre, 3, padding="same", use_bias=False,
                          kernel_regularizer=keras.regularizers.l2(1e-4), name=f"konv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(name=f"havuz{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    logit = layers.Dense(N_SINIF, name="logit")(x)
    return keras.Model(girdi, layers.Softmax(name="olasilik")(logit), name="kucuk_cnn")


def mobilenetv2():
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    x = layers.Rescaling(1 / 127.5, offset=-1.0, name="olcekle")(girdi)  # 0-255 → -1…1
    taban = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x,
                                           input_shape=(GORUNTU, GORUNTU, 3))
    for katman in taban.layers:
        katman.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(taban.output)
    x = layers.Dropout(0.3, name="dropout")(x)
    logit = layers.Dense(N_SINIF, name="logit")(x)
    return keras.Model(girdi, layers.Softmax(name="olasilik")(logit), name="mobilenetv2")


UST_KATMANLAR = ("gap", "dropout", "logit", "olasilik")


def ince_ayara_ac(model, baslangic):
    """Tabanın `baslangic` katmanından sonrasını açar; BatchNorm katmanları donuk kalır."""
    acik = False
    for katman in model.layers:
        if katman.name == baslangic:
            acik = True
        if katman.name in UST_KATMANLAR:
            katman.trainable = True
        else:
            katman.trainable = acik and not isinstance(katman, layers.BatchNormalization)


def derle(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def egitilebilir_parametre(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def egit(model, artirma, epoch, sabir, lr_azalt=False):
    geri = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=sabir, restore_best_weights=True)]
    if lr_azalt:
        geri.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                      patience=max(2, sabir // 2), min_lr=1e-6))
    t0 = time.time()
    gecmis = model.fit(veri_seti("train", artirma), validation_data=veri_seti("val"), epochs=epoch,
                       class_weight=SINIF_AGIRLIK, callbacks=geri, verbose=2)
    return {k: [float(v) for v in degerler] for k, degerler in gecmis.history.items()}, time.time() - t0


def kayitli_ya_da_egit(ad, egitim_fonksiyonu):
    """Model Drive'da kayıtlıysa yükler, değilse eğitip kaydeder (defter yarıda kalırsa baştan eğitmemek için)."""
    if HIZLI_DENEME:
        ad = ad + "_hizli"
    model_yolu, bilgi_yolu = MODEL_DIR / f"{ad}.keras", MODEL_DIR / f"{ad}_bilgi.json"
    if model_yolu.exists() and bilgi_yolu.exists() and not YENIDEN_EGIT:
        print(f"{ad}: kayıtlı model yükleniyor ({model_yolu.name})")
        return keras.models.load_model(str(model_yolu)), json.loads(bilgi_yolu.read_text(encoding="utf-8"))
    model, bilgi = egitim_fonksiyonu()
    model.save(str(model_yolu))
    bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False), encoding="utf-8")
    print(f"{ad}: kaydedildi ({model_yolu.name})")
    return model, bilgi


ornek_mn = mobilenetv2()
print(f"Küçük CNN: {kucuk_cnn().count_params():,} parametre")
print(f"MobileNetV2: {ornek_mn.count_params():,} parametre, 1. aşamada eğitilen {egitilebilir_parametre(ornek_mn):,}")
for _surum, _ayar in MN_AYARLAR.items():
    ince_ayara_ac(ornek_mn, _ayar["ince_bas"])
    print(f"MobileNetV2 {_surum} ince ayarda eğitilen ({_ayar['ince_bas']} sonrası): {egitilebilir_parametre(ornek_mn):,} parametre")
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
def kucuk_egitimi(artirma):
    def calistir():
        keras.utils.set_random_seed(SEED)
        model = kucuk_cnn()
        derle(model, LR_KUCUK)
        gecmis, sure = egit(model, artirma, EPOCH_KUCUK, SABIR_KUCUK, lr_azalt=True)
        return model, {"gecmis": gecmis, "sure_sn": sure, "artirma": artirma, "parametre": int(model.count_params())}
    return calistir


kucuk_artirmali, bilgi_kucuk_artirmali = kayitli_ya_da_egit("kucuk_cnn_artirmali", kucuk_egitimi(True))
kucuk_artirmasiz, bilgi_kucuk_artirmasiz = kayitli_ya_da_egit("kucuk_cnn_artirmasiz", kucuk_egitimi(False))


def egri_ciz(ax_kayip, ax_dogruluk, gecmis, baslik, ince_baslangic=None):
    tur = np.arange(1, len(gecmis["loss"]) + 1)
    ax_kayip.plot(tur, gecmis["loss"], label="eğitim")
    ax_kayip.plot(tur, gecmis["val_loss"], label="doğrulama")
    ax_dogruluk.plot(tur, gecmis["accuracy"], label="eğitim")
    ax_dogruluk.plot(tur, gecmis["val_accuracy"], label="doğrulama")
    for ax, ad in ((ax_kayip, "Kayıp"), (ax_dogruluk, "Doğruluk")):
        if ince_baslangic:
            ax.axvline(ince_baslangic + 0.5, color="gray", ls=":", lw=1)
            ax.text(ince_baslangic + 0.7, ax.get_ylim()[1], " ince ayar", va="top", fontsize=8, color="gray")
        ax.set_title(f"{baslik}: {ad.lower()}", fontsize=10)
        ax.set_xlabel("Tur (epoch)")
        ax.set_ylabel(ad)
        ax.legend(fontsize=8)
    ax_dogruluk.set_ylim(0, 1.02)


fig, axes = plt.subplots(2, 2, figsize=(11, 7))
egri_ciz(axes[0][0], axes[0][1], bilgi_kucuk_artirmali["gecmis"], "Küçük CNN, artırmalı")
egri_ciz(axes[1][0], axes[1][1], bilgi_kucuk_artirmasiz["gecmis"], "Küçük CNN, artırmasız")
fig.suptitle("Veri artırma aşırı öğrenmeyi azaltıyor mu?", fontsize=12, fontweight="bold")
fig.tight_layout()
kaydet(fig, "03_egriler_kucuk_cnn.png")
for ad, b in (("artırmalı", bilgi_kucuk_artirmali), ("artırmasız", bilgi_kucuk_artirmasiz)):
    g = b["gecmis"]
    en_iyi = int(np.argmin(g["val_loss"]))
    print(f"Küçük CNN {ad}: {len(g['loss'])} tur, {b['sure_sn'] / 60:.1f} dk | en iyi turda eğitim doğruluğu "
          f"{g['accuracy'][en_iyi]:.3f}, doğrulama doğruluğu {g['val_accuracy'][en_iyi]:.3f}")

# %% [markdown]
# ## 6) MobileNetV2: iki aşamalı transfer learning
# 1. **Yalnız yeni katmanlar:** taban donuk, öğrenme oranı 1e-3, en fazla 15 tur.
# 2. **İnce ayar:** `block_13_expand` katmanından sonrası açılır, öğrenme oranı 1e-5, en fazla 25 tur. BatchNorm katmanları donuk kalır.
#
# İki aşamada da veri artırma, sınıf ağırlıkları ve erken durdurma kullanılır.
#
# Daha uzun eğitim ve daha güçlü ince ayar, beş farklı modelle birlikte **04_model_karsilastirma** defterinde denenir.

# %%
def mobilenet_egitimi(ayar):
    def calistir():
        keras.utils.set_random_seed(SEED)
        model = mobilenetv2()
        derle(model, ayar["lr_bas"])
        gecmis1, sure1 = egit(model, True, ayar["epoch_bas"], ayar["sabir_bas"])
        ince_ayara_ac(model, ayar["ince_bas"])
        derle(model, ayar["lr_ince"])
        gecmis2, sure2 = egit(model, True, ayar["epoch_ince"], ayar["sabir_ince"], lr_azalt=ayar["lr_azalt"])
        gecmis = {k: gecmis1[k] + gecmis2[k] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}
        return model, {"gecmis": gecmis, "asama1_tur": len(gecmis1["loss"]), "asama2_tur": len(gecmis2["loss"]),
                       "sure_sn": sure1 + sure2, "artirma": True, "parametre": int(model.count_params()),
                       "ince_ayar_parametre": egitilebilir_parametre(model), "ayar": ayar}
    return calistir


MN_MODEL, MN_BILGI = {}, {}
for surum, ayar in MN_AYARLAR.items():
    MN_MODEL[surum], MN_BILGI[surum] = kayitli_ya_da_egit(MN_DOSYA[surum], mobilenet_egitimi(ayar))

fig, axes = plt.subplots(len(MN_AYARLAR), 2, figsize=(11, 3.8 * len(MN_AYARLAR)), squeeze=False)
for r, surum in enumerate(MN_AYARLAR):
    egri_ciz(axes[r][0], axes[r][1], MN_BILGI[surum]["gecmis"], f"MobileNetV2 {surum}",
             ince_baslangic=MN_BILGI[surum]["asama1_tur"])
fig.tight_layout()
kaydet(fig, "03_egriler_mobilenetv2.png")
for surum, b in MN_BILGI.items():
    print(f"MobileNetV2 {surum}: 1. aşama {b['asama1_tur']} tur, 2. aşama {b['asama2_tur']} tur, "
          f"toplam {b['sure_sn'] / 60:.1f} dk")

# Hangi sürüm kullanılacak? Doğrulama macro F1'e göre (test setine bakılmadan)
MN_DOGRULAMA_F1 = {s: float(f1_score(Y_VAL, MN_MODEL[s].predict(X_VAL.astype(np.float32), batch_size=64, verbose=0)
                                     .argmax(1), average="macro")) for s in MN_AYARLAR}
SECILEN = max(MN_DOGRULAMA_F1, key=MN_DOGRULAMA_F1.get)
mobilenet, bilgi_mobilenet = MN_MODEL[SECILEN], MN_BILGI[SECILEN]
ANA = f"MobileNetV2 {SECILEN}"
print("Doğrulama macro F1:", {s: round(v, 3) for s, v in MN_DOGRULAMA_F1.items()}, "→ seçilen:", SECILEN)

# %% [markdown]
# ## 7) Doğrulama seti sonuçları
# Modeller eğitim sırasında doğrulama setine bakarak durduruldu. Burada bütün modeller doğrulama setinde karşılaştırılır. Test seti henüz kullanılmadı.

# %%
MODELLER = {"Küçük CNN (artırmasız)": kucuk_artirmasiz, "Küçük CNN (artırmalı)": kucuk_artirmali}
BILGI = {"Küçük CNN (artırmasız)": bilgi_kucuk_artirmasiz, "Küçük CNN (artırmalı)": bilgi_kucuk_artirmali}
for surum in MN_AYARLAR:
    MODELLER[f"MobileNetV2 {surum}"] = MN_MODEL[surum]
    BILGI[f"MobileNetV2 {surum}"] = MN_BILGI[surum]


def olasiliklar(model, X):
    return model.predict(X.astype(np.float32), batch_size=64, verbose=0)


dogrulama = {}
for ad, model in MODELLER.items():
    tahmin = olasiliklar(model, X_VAL).argmax(1)
    dogrulama[ad] = {"dogruluk": float(accuracy_score(Y_VAL, tahmin)),
                     "macro_f1": float(f1_score(Y_VAL, tahmin, average="macro"))}
goster(pd.DataFrame(dogrulama).T.round(3).rename(columns={"dogruluk": "doğrulama doğruluğu",
                                                          "macro_f1": "doğrulama macro F1"}))

# %% [markdown]
# ## 8) Test seti: bir kez ölçüm ve karşılaştırma
# Bütün derin modeller ve klasik yöntem (02 defterinden) test setinde karşılaştırılır.
#
# Ana model, 6. adımda doğrulama setine göre seçilen MobileNetV2 sürümü. Onun için ayrıca şunlar çıkarılır:
# - sınıf başına kesinlik, duyarlılık ve F1
# - karışıklık matrisi
# - ROC ve PR eğrileri (her sınıf için, bire karşı hepsi)
# - iki zemin türünde ayrı doğruluk
#
# Makaledeki sonuç (MobileNetV2 %88,15) rastgele bölmeyle alınmıştı. Bizim bölmemiz aynı nesnenin fotoğraflarını ayırdığı için daha zorlu.

# %%
TEST_OLASILIK = {ad: olasiliklar(model, X_TEST) for ad, model in MODELLER.items()}
zemin_test = df["zemin"].to_numpy()[IDX["test"]]
satirlar = []
klasik_yolu = OUT_DIR / "sonuclar_klasik.json"
if klasik_yolu.exists():
    klasik = json.loads(klasik_yolu.read_text(encoding="utf-8"))
    satirlar.append({"model": "Klasik: HOG + renk + SVM", "test doğruluğu": klasik["test"]["dogruluk"],
                     "test macro F1": klasik["test"]["macro_f1"],
                     "gri zemin doğruluğu": klasik["test"]["zemin_dogruluk"]["gri"],
                     "soğuk zemin doğruluğu": klasik["test"]["zemin_dogruluk"]["soguk"], "parametre": None})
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
    satirlar.append({"model": ad, "test doğruluğu": TEST_SONUC[ad]["dogruluk"], "test macro F1": TEST_SONUC[ad]["macro_f1"],
                     "gri zemin doğruluğu": TEST_SONUC[ad]["zemin_dogruluk"]["gri"],
                     "soğuk zemin doğruluğu": TEST_SONUC[ad]["zemin_dogruluk"]["soguk"],
                     "parametre": BILGI[ad]["parametre"]})
karsilastirma = pd.DataFrame(satirlar).set_index("model")
goster(karsilastirma.round(3))
karsilastirma.round(4).to_csv(OUT_DIR / "karsilastirma_tablosu.csv", encoding="utf-8")

fig, ax = plt.subplots(figsize=(8, 0.6 * len(karsilastirma) + 1.4))
yer = np.arange(len(karsilastirma))
ax.barh(yer - 0.2, karsilastirma["test macro F1"], height=0.38, color="#2f7d4f", label="macro F1")
ax.barh(yer + 0.2, karsilastirma["test doğruluğu"], height=0.38, color="#9cc9ad", label="doğruluk")
for k, (f1, dog) in enumerate(zip(karsilastirma["test macro F1"], karsilastirma["test doğruluğu"])):
    ax.text(f1 + 0.005, k - 0.2, f"{f1:.3f}", va="center", fontsize=8)
    ax.text(dog + 0.005, k + 0.2, f"{dog:.3f}", va="center", fontsize=8)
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
P_MN = TEST_OLASILIK[ANA]
tahmin_mn = P_MN.argmax(1)
k, d, f, n = precision_recall_fscore_support(Y_TEST, tahmin_mn, labels=range(N_SINIF), zero_division=0)
rapor_mn = pd.DataFrame({"kesinlik": k, "duyarlılık": d, "F1": f, "test görüntüsü": n},
                        index=[TR[c] for c in SINIFLAR]).round(3)
goster(rapor_mn)
rapor_mn.to_csv(OUT_DIR / "mobilenetv2_sinif_raporu.csv", encoding="utf-8")

cm = confusion_matrix(Y_TEST, tahmin_mn, labels=range(N_SINIF), normalize="true")
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
for i in range(N_SINIF):
    for j in range(N_SINIF):
        if cm[i, j] >= 0.005:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if cm[i, j] > 0.5 else "black")
etiketler = [TR[c] for c in SINIFLAR]
ax.set_xticks(range(N_SINIF))
ax.set_xticklabels(etiketler, rotation=45, ha="right")
ax.set_yticks(range(N_SINIF))
ax.set_yticklabels(etiketler)
ax.set_xlabel("Tahmin edilen sınıf")
ax.set_ylabel("Gerçek sınıf")
ax.set_title(f"{ANA}, test seti (satıra göre normalize)\n"
             f"doğruluk {TEST_SONUC[ANA]['dogruluk']:.3f}, macro F1 {TEST_SONUC[ANA]['macro_f1']:.3f}")
fig.colorbar(im, ax=ax, fraction=0.046)
kaydet(fig, "03_karisiklik_mobilenetv2.png")

# ROC ve PR eğrileri (her sınıf, bire karşı hepsi)
Y1 = np.eye(N_SINIF)[Y_TEST]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
renkler = plt.cm.tab10(np.arange(N_SINIF))
for c in range(N_SINIF):
    fpr, tpr, _ = roc_curve(Y1[:, c], P_MN[:, c])
    kes, duy, _ = precision_recall_curve(Y1[:, c], P_MN[:, c])
    axes[0].plot(fpr, tpr, color=renkler[c], lw=1.3, label=f"{TR[SINIFLAR[c]]} (AUC {roc_auc_score(Y1[:, c], P_MN[:, c]):.3f})")
    axes[1].plot(duy, kes, color=renkler[c], lw=1.3, label=f"{TR[SINIFLAR[c]]} (AP {average_precision_score(Y1[:, c], P_MN[:, c]):.3f})")
axes[0].plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
axes[0].set_xlabel("Yanlış pozitif oranı")
axes[0].set_ylabel("Doğru pozitif oranı (duyarlılık)")
axes[0].set_title(f"ROC eğrileri, macro AUC {TEST_SONUC[ANA]['macro_auc']:.3f}")
axes[1].set_xlabel("Duyarlılık")
axes[1].set_ylabel("Kesinlik")
axes[1].set_title("Kesinlik-duyarlılık (PR) eğrileri")
for ax in axes:
    ax.legend(fontsize=7, loc="lower right" if ax is axes[0] else "lower left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
fig.suptitle(f"{ANA}, test seti", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "03_roc_pr_mobilenetv2.png")

# Güven eşiği: model emin değilse uygulama "tekrar çek" diyecek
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
rng = np.random.default_rng(SEED)
dogru_i = rng.choice(np.nonzero(tahmin_mn == Y_TEST)[0], size=min(8, int((tahmin_mn == Y_TEST).sum())), replace=False)
yanlis_i = rng.choice(np.nonzero(tahmin_mn != Y_TEST)[0], size=min(8, int((tahmin_mn != Y_TEST).sum())), replace=False)
fig, axes = plt.subplots(2, 8, figsize=(16, 5.6))
for r, (secim, renk) in enumerate(((dogru_i, "#2f7d4f"), (yanlis_i, "#b3261e"))):
    for k in range(8):
        ax = axes[r][k]
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= len(secim):
            ax.axis("off")
            continue
        i = secim[k]
        ax.imshow(X_TEST[i])
        ax.set_title(f"gerçek: {TR[SINIFLAR[Y_TEST[i]]]}\ntahmin: {TR[SINIFLAR[tahmin_mn[i]]]} (%{100 * guven[i]:.0f})",
                     fontsize=7.5, color=renk)
        for kenar in ax.spines.values():
            kenar.set_edgecolor(renk)
            kenar.set_linewidth(2)
fig.suptitle(f"{ANA}: test setinden doğru (üst) ve yanlış (alt) tahminler, parantezde güven",
             fontsize=11, fontweight="bold")
fig.subplots_adjust(top=0.84, bottom=0.02, left=0.01, right=0.99, hspace=0.45, wspace=0.08)
kaydet(fig, "03_ornek_tahminler_mobilenetv2.png")

# %% [markdown]
# ## 10) Grad-CAM: model görüntünün neresine bakıyor?
# Grad-CAM, tahmin edilen sınıfın puanının (logit) son konvolüsyon katmanına (`out_relu`, 7×7) göre gradyanını kullanır ve bir ısı haritası çıkarır. Kırmızı bölgeler kararı en çok etkileyen yerlerdir.
#
# Isı haritası nesnenin üstündeyse model doğru yere bakıyor demektir. Zemindeyse kısa yol öğrenmiş olabilir. 6 doğru ve 6 yanlış tahmin gösterilir.

# %%
grad_model = keras.Model(mobilenet.inputs, [mobilenet.get_layer("out_relu").output, mobilenet.get_layer("logit").output])


def grad_cam(resim, sinif=None):
    x = tf.convert_to_tensor(resim[None].astype(np.float32))
    with tf.GradientTape() as tape:
        konv, logit = grad_model(x, training=False)
        if sinif is None:
            sinif = int(tf.argmax(logit[0]))
        puan = logit[:, sinif]
    gradyan = tape.gradient(puan, konv)
    agirlik = tf.reduce_mean(gradyan, axis=(1, 2))                    # her kanalın önemi
    harita = tf.nn.relu(tf.reduce_sum(konv * agirlik[:, None, None, :], axis=-1))[0]
    harita = harita / (tf.reduce_max(harita) + 1e-9)
    harita = tf.image.resize(harita[..., None], (GORUNTU, GORUNTU), method="bilinear")[..., 0]
    return harita.numpy(), sinif


secim = list(dogru_i[:6]) + list(yanlis_i[:6])
fig, axes = plt.subplots(4, 6, figsize=(14, 10.2))
for k, i in enumerate(secim):
    r, c = divmod(k, 6)  # r=0: doğru tahminler, r=1: yanlış tahminler
    harita, sinif = grad_cam(X_TEST[i])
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
def tflite_cevir(model, yarim=False):
    klasor = tempfile.mkdtemp(prefix="savedmodel_")
    model.export(klasor)  # TensorFlow SavedModel
    donusturucu = tf.lite.TFLiteConverter.from_saved_model(klasor)
    if yarim:
        donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
        donusturucu.target_spec.supported_types = [tf.float16]
    return donusturucu.convert()


try:
    Yorumlayici = tf.lite.Interpreter
except AttributeError:  # yeni TensorFlow sürümlerinde yorumlayıcı ayrı pakette (LiteRT)
    import subprocess

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ai-edge-litert"], check=True)
    from ai_edge_litert.interpreter import Interpreter as Yorumlayici


def tflite_tahmin(model_bayt, X):
    yorum = Yorumlayici(model_content=model_bayt)
    yorum.allocate_tensors()
    giris, cikis = yorum.get_input_details()[0], yorum.get_output_details()[0]
    sonuc, sureler = [], []
    for resim in X:
        t0 = time.perf_counter()
        yorum.set_tensor(giris["index"], resim[None].astype(np.float32))
        yorum.invoke()
        sonuc.append(yorum.get_tensor(cikis["index"])[0].copy())
        sureler.append(1000 * (time.perf_counter() - t0))
    return np.array(sonuc), float(np.median(sureler)), giris, cikis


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

(MOBIL_DIR / "labels.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
model_bilgisi = {
    "model": f"MobileNetV2 {SECILEN} (ImageNet ön eğitimli, RealWaste ile ince ayar)",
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
sonuc = {
    "tarih": time.strftime("%Y-%m-%d %H:%M"),
    "ortam": "colab" if IN_COLAB else "yerel",
    "donanim": GPU_ADI,
    "surumler": {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__,
                 "numpy": np.__version__},
    "ayarlar": {"goruntu": GORUNTU, "batch": BATCH, "kucuk_cnn": {"epoch_ust": EPOCH_KUCUK, "sabir": SABIR_KUCUK, "lr": LR_KUCUK},
                "mobilenetv2": MN_AYARLAR,
                "sinif_agirligi": {SINIFLAR[i]: w for i, w in SINIF_AGIRLIK.items()}, "hizli_deneme": HIZLI_DENEME},
    "egitim": {ad: {k: v for k, v in b.items() if k != "gecmis"} | {"tur": len(b["gecmis"]["loss"])}
               for ad, b in BILGI.items()},
    "mobilenetv2_secim": {"olcut": "doğrulama macro F1 (test setine bakılmadan)", "dogrulama_macro_f1": MN_DOGRULAMA_F1,
                          "secilen": SECILEN, "ana_model": ANA},
    "dogrulama": dogrulama,
    "test": TEST_SONUC,
    "mobilenetv2_sinif": rapor_mn.to_dict(orient="index"),
    "guven_esigi": esik_tablosu.to_dict(orient="records"),
    "tflite": TFLITE,
}
(OUT_DIR / "sonuclar_derin.json").write_text(
    json.dumps(sonuc, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
    encoding="utf-8")
print("Kaydedildi:", OUT_DIR / "sonuclar_derin.json")
for ad, s in TEST_SONUC.items():
    print(f"TEST {ad}: doğruluk {s['dogruluk']:.3f} | macro F1 {s['macro_f1']:.3f} | macro AUC {s['macro_auc']:.3f}")
