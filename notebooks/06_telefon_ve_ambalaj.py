# %% [markdown]
# # 06 · Telefon fotoğrafları ve ambalaj verisiyle ikinci tur
#
# **Neden:** 05'te eğitilen model (v2), telefonla çekilen 103 ev fotoğrafında %34'ten %48'e çıktı ama üç nesne tipinde takıldı: küçük karton kutular (kağıt sanılıyor), cam şişeler (plastik sanılıyor) ve renkli çikolata/cips ambalajları. Bu defter 05'in eğitim verisine yalnız bu eksikleri hedefleyen veri ekler.
#
# | Eklenen | Ne için | Lisans |
# |---|---|---|
# | TACO (Zenodo 3587843), etiketli kutulardan kesilen nesneler | ambalaj, karton kutu, cam şişe, dağınık zemin | CC BY 4.0 |
# | Garbage Dataset'ten ek 400 cam ve 400 karton | cam şişe, ürün kutusu | MIT |
# | Ev atığı setinin `default` klasörlerinden karton ambalaj ve cam kozmetik şişesi | ilaç/parfüm kutusu, parfüm şişesi | MIT |
# | Telefonla çekilen 103 fotoğraf (30 nesne) | gerçek kullanım koşulu | kendi çekimimiz |
#
# **Kurallar (sonuçlar görülmeden önce yazıldı):**
# - 05'in bölmesi (`ek_veri.csv`) ve RealWaste bölmesi aynen kalır. Yeni ek görüntülerden, bu doğrulama/test görüntülerine çok benzeyenler atılır.
# - Telefon fotoğraflarının **hepsi eğitime** girer. Bu yüzden 103 fotoğraf artık test sayılmaz; son test, başka nesnelerle çekilecek yeni fotoğraflarla yapılır.
# - **Aday olma koşulu (yalnız doğrulama setleriyle):** RealWaste'te kayıp eski modele göre 0,03'ü, ek veride kayıp v2'ye göre 0,02'yi geçmeyecek ve TACO'da v2'den iyi olacak. Son seçim yeni telefon fotoğraflarıyla, v2 ile v3 arasında yapılır.
#
# **Colab'da çalıştırma:** GPU seçili olmalı. Tümünü çalıştır. Yaklaşık 1-1,5 saat sürer. Biten model Drive'a kaydedilir, yarıda kalırsa kaldığı yerden sürer.
#
# **Eski dosyalara dokunmaz:** çıktılar `mobil_v3/`, `modeller/v3_*`, `sekiller/06_*`.

# %%
# 1) Ayarlar
# Standart kütüphaneler
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

# Sayısal işlemler, tablolar ve görüntü okuma
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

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
# Başarı ölçüleri
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

# Tohum sabit: ağlar her çalıştırmada aynı rastgele sayılarla başlar
SEED = 42
keras.utils.set_random_seed(SEED)

YENIDEN_EGIT = False   # True: kayıtlı v3 modelleri olsa bile yeniden eğit
HIZLI_DENEME = False   # True: her model 1+1 tur eğitilir (yalnız kodun çalıştığını denemek için)
# Ağlar ImageNet'te öğrendikleri ağırlıklarla başlar
ON_EGITIM = "imagenet"

# Klasörler: Colab'da çıktılar Drive'a, bilgisayarda proje klasörüne yazılır
if IN_COLAB:
    from google.colab import drive

    drive.mount("/content/drive")
    DATA_ROOT = Path("/content/data")
    OUT_DIR = Path("/content/drive/MyDrive/DersProje/ciktilar")
else:
    # Bilgisayarda: proje klasörünü bul
    if "__file__" in globals():
        ROOT = Path(__file__).resolve().parents[1]
    else:
        ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    DATA_ROOT = ROOT / "data"
    OUT_DIR = ROOT / "ciktilar"

SON_EK = "_hizli" if HIZLI_DENEME else ""   # deneme çıktıları gerçek çıktılarla karışmasın
DATA_DIR = DATA_ROOT / "realwaste" / "RealWaste"
EK_DIR = DATA_ROOT / "ek_224"
FIG_DIR = OUT_DIR / "sekiller"
MODEL_DIR = OUT_DIR / "modeller"
MOBIL_DIR = OUT_DIR / f"mobil_v3{SON_EK}"
for d in (DATA_ROOT, EK_DIR, OUT_DIR, FIG_DIR, MODEL_DIR, MOBIL_DIR):
    d.mkdir(parents=True, exist_ok=True)
SPLITS_YOLU = OUT_DIR / "splits.csv"
EK_YOLU = OUT_DIR / "ek_veri.csv"          # 05 defterinin bölmesi, değişmez
EK3_YOLU = OUT_DIR / "ek_veri_v3.csv"      # bu defterde eklenenler
TELEFON_ZIP = OUT_DIR / "telefon_egitim.zip"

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
EN_COK = 500              # ek veride kaynak ve sınıf başına en fazla görüntü
# 01 defterinde eşik 0,88'di, ama orada PyTorch ağırlıkları vardı. Buradaki Keras ağırlıklarıyla RealWaste'te ölçüldü:
# 0,88 eşiği 01'in benzer çiftlerinin %27'sini, 0,80 eşiği %86'sını yakalıyor (en büyük grup 107 görüntü).
BENZERLIK = 0.80
IZIN_VERILEN_KAYIP = 0.03  # RealWaste doğrulamasında göze alınan en büyük macro F1 kaybı (eski modele göre)
IZIN_EK_KAYIP = 0.02  # ek veri doğrulamasında göze alınan en büyük kayıp (v2'ye göre)
EK_CAM_KARTON = 400       # Garbage Dataset'ten cam ve karton için ek görüntü
TELEFON_TEKRAR = 4        # 103 fotoğraf her turda 4 kez (her seferinde farklı artırmayla) görülür
# TACO veri setinin adresi, boyutu ve dosyanın bozulmadığını gösteren özeti (MD5)
TACO_URL = "https://zenodo.org/records/3587843/files/TACO.zip?download=1"
TACO_BOYUT, TACO_MD5 = 2_719_810_615, "e9149407d883e21a8d224feef8210920"
TACO_EN_KISA = 150        # nesnenin uzun kenarı bundan küçükse kesit bulanık olur, alınmaz
# 04 defterindeki tarifin aynısı
TARIF = {"epoch_bas": 20, "sabir_bas": 4, "lr_bas": 1e-3, "acik_oran": 0.30,
         "epoch_ince": 25, "sabir_ince": 5, "lr_ince": 1e-4}
UYELER = ["EfficientNetV2B0", "ConvNeXtTiny"]   # önce hızlı olan
# Deneme kipinde yalnız 1+1 tur: amaç kodun çalıştığını görmek
if HIZLI_DENEME:
    TARIF.update(epoch_bas=1, epoch_ince=1)

# Grafiklerin ortak görünümü
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})


# Şekli klasöre kaydeder, defterde gösterir
def kaydet(fig, ad):
    fig.savefig(FIG_DIR / ad.replace(".png", f"{SON_EK}.png"), dpi=150, bbox_inches="tight")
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


# Colab'da ekran kartı (GPU) seçili değilse dur: eğitim işlemcide çok uzun sürer
gpular = tf.config.list_physical_devices("GPU")
print(f"Ortam: {'Colab' if IN_COLAB else 'yerel'} | TensorFlow {tf.__version__} | Keras {keras.__version__} | GPU: {len(gpular)}")
if IN_COLAB:
    assert gpular, "GPU yok. Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU, sonra yeniden çalıştırın."

# %% [markdown]
# ## 2) RealWaste ve bölme dosyası
# 04 defteriyle aynı.

# %%
# Veri yoksa indir, kontrol et ve zip'i aç
if not DATA_DIR.exists():
    zip_yolu = DATA_ROOT / "realwaste.zip"
    print("RealWaste indiriliyor (yaklaşık 690 MB)...")
    urllib.request.urlretrieve(UCI_URL, zip_yolu)
    assert zip_yolu.stat().st_size == ZIP_BOYUT, "Zip boyutu beklenenden farklı: indirme yarım kalmış olabilir, hücreyi yeniden çalıştırın."
    with zipfile.ZipFile(zip_yolu) as z:
        for ad in z.namelist():
            assert not ad.startswith(("/", "\\")) and ".." not in Path(ad).parts, f"Güvensiz yol: {ad}"
        z.extractall(DATA_ROOT)
    (DATA_ROOT / "realwaste-main").rename(DATA_ROOT / "realwaste")
    zip_yolu.unlink()

# 01 defterinin bölmesi: RealWaste'in eğitim, doğrulama ve test ayrımı hiç değişmez
df = pd.read_csv(SPLITS_YOLU)
eksik = [d for d in df["dosya"] if not (DATA_DIR / d).exists()]
assert not eksik, f"splits.csv ile veri uyuşmuyor ({len(eksik)} dosya eksik)"
# Sınıf adları ve numaraları (0-8)
SINIFLAR = sorted(df["sinif"].unique())
N_SINIF = len(SINIFLAR)
SINIF_NO = {c: i for i, c in enumerate(SINIFLAR)}
assert set(SINIFLAR) == set(TR)
df["yol"] = [str(DATA_DIR / d) for d in df["dosya"]]
print("RealWaste:", df["bolum"].value_counts().to_dict())

# %% [markdown]
# ## 3) Ek veri setleri
# Klasör adları bizim 9 sınıfa eşlenir. Anlamı belirsiz olanlar alınmaz:
# - **pil:** tehlikeli atık, bizim sınıflarda yok.
# - **kağıt bardak ve köpük (strafor):** RealWaste'te hangi sınıfa girdiği belirsiz.
#
# **Bitki** sınıfı için bu iki veri setinde ayrı klasör yok. Bitki yalnız RealWaste'ten öğrenilir; bu bir sınırlılıktır.
#
# Görüntüler uygulamadaki gibi ortadan kare kırpılıp 224×224'e küçültülür.

# %%
# Garbage Dataset'in klasörleri hangi sınıfa karşılık geliyor? None: alınmaz
GD = {"metal": "Metal", "glass": "Glass", "biological": "Food Organics", "paper": "Paper", "cardboard": "Cardboard",
      "plastic": "Plastic", "clothes": "Textile Trash", "shoes": "Textile Trash", "trash": "Miscellaneous Trash", "battery": None}
# Ev atığı setinde 30 klasör var: adın içinde geçen ilk anahtar kelimeye göre eşlenir (sıra önemli)
EV = [("styrofoam", None), ("paper_cup", None), ("cardboard", "Cardboard"), ("plastic", "Plastic"), ("glass", "Glass"),
      ("aluminum", "Metal"), ("steel", "Metal"), ("aerosol", "Metal"), ("newspaper", "Paper"), ("office_paper", "Paper"),
      ("magazine", "Paper"), ("food_waste", "Food Organics"), ("eggshell", "Food Organics"), ("coffee", "Food Organics"),
      ("tea_bag", "Food Organics"), ("clothing", "Textile Trash"), ("shoe", "Textile Trash")]
UZANTI = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# Ev atığı setindeki klasör adından sınıfı bulur
def ev_sinifi(klasor):
    ad = klasor.lower().replace(" ", "_").replace("-", "_")
    for anahtar, sinif in EV:
        if anahtar in ad:
            return sinif
    raise ValueError(f"Eşlenmemiş klasör: {klasor}")


# Veri setini Kaggle'dan indirir
def kaggle_indir(ad):
    import kagglehub  # Colab'da hazır gelir; herkese açık veri setleri için hesap istemez

    return Path(kagglehub.dataset_download(ad))


def ek_dosyalari_listele(gd_kok, ev_kok):
    """(kaynak, alt klasör, sınıf, yol) satırları. Yol sırası sabittir, seçim her çalıştırmada aynı çıkar."""
    satir = []
    # Garbage Dataset: özgün görüntülerin klasörü
    gd_ust = next(p for p in sorted(gd_kok.rglob("original")) if p.is_dir())
    for kl in sorted(p for p in gd_ust.iterdir() if p.is_dir()):
        assert kl.name.lower() in GD, f"Eşlenmemiş klasör: {kl.name}"
        sinif = GD[kl.name.lower()]
        if sinif:
            satir += [("garbage", kl.name, sinif, str(f)) for f in sorted(kl.rglob("*")) if f.suffix.lower() in UZANTI]
    # Ev atığı seti: yalnız gerçek ortamda çekilmiş fotoğraflar
    for rw in sorted(p for p in ev_kok.rglob("real_world") if p.is_dir()):
        sinif = ev_sinifi(rw.parent.name)
        if sinif:
            satir += [("evatigi", rw.parent.name, sinif, str(f)) for f in sorted(rw.iterdir()) if f.suffix.lower() in UZANTI]
    return pd.DataFrame(satir, columns=["kaynak", "klasor", "sinif", "ham_yol"])


def ornekle(tum):
    """Kaynak ve sınıf başına en fazla EN_COK görüntü; sınıfın alt klasörlerinden dengeli."""
    rng = np.random.default_rng(SEED)
    secilen = []
    for _, g in tum.groupby(["kaynak", "sinif"], sort=True):
        # Önce karıştır, sonra alt klasörlerden sırayla birer birer al
        g = g.iloc[rng.permutation(len(g))].copy()
        g["sira"] = g.groupby("klasor").cumcount()
        secilen.append(g.sort_values(["sira", "klasor"], kind="stable").head(EN_COK).drop(columns="sira"))
    return pd.concat(secilen, ignore_index=True)


def kare_224(ham, hedef):
    """Uygulamadaki ön işleme: yön düzelt, ortadan kare kırp, 224'e küçült. Bozuk ya da çok küçük dosyada False."""
    if hedef.exists():
        return True
    try:
        with Image.open(ham) as im:
            # Fotoğrafı çekildiği yöne göre döndür
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):  # saydam zemin siyaha dönmesin
                im = im.convert("RGBA")
                zemin = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(zemin, im)
            im = im.convert("RGB")
    except Exception:
        return False
    # Kısa kenarı 100 pikselden küçükse alma
    k = min(im.size)
    if k < 100:
        return False
    # Ortadan kare kırp, 224×224'e küçültüp kaydet
    x, y = (im.width - k) // 2, (im.height - k) // 2
    hedef.parent.mkdir(parents=True, exist_ok=True)
    im.crop((x, y, x + k, y + k)).resize((GORUNTU, GORUNTU), Image.BILINEAR).save(hedef, quality=95)
    return True


# İki veri setini indir, kullanılabilir görüntüleri listele
gd_kok = kaggle_indir("sumn2u/garbage-classification-v2/versions/12")
ev_kok = kaggle_indir("alistairking/recyclable-and-household-waste-classification/versions/1")
tum_ek = ek_dosyalari_listele(gd_kok, ev_kok)
assert {"garbage", "evatigi"} == set(tum_ek["kaynak"]), "Ek veri setlerinden biri boş geldi"
print("Kullanılabilir ek görüntü:")
goster(tum_ek.pivot_table(index="sinif", columns="kaynak", values="ham_yol", aggfunc="count", fill_value=0))

# Sınıf başına sayıyı sınırla, her görüntüye tek bir ad ver
ek = ornekle(tum_ek)
ek["dosya"] = [f"{k}/{s}/{Path(kl).name}_{Path(h).stem}.jpg".replace(" ", "_")
               for k, s, kl, h in zip(ek["kaynak"], ek["sinif"], ek["klasor"], ek["ham_yol"])]
ek = ek.drop_duplicates("dosya").reset_index(drop=True)
ek["yol"] = [str(EK_DIR / d) for d in ek["dosya"]]
# Görüntüleri 224×224 kaydet; açılmayan ya da çok küçük olanları çıkar
saglam = np.array([kare_224(h, Path(y)) for h, y in zip(ek["ham_yol"], ek["yol"])])
print(f"Seçilen ek görüntü: {len(ek)}, okunamayan ya da çok küçük: {int((~saglam).sum())}")
ek = ek[saglam].reset_index(drop=True)

# 05'in bölmesi aynen uygulanır
assert EK_YOLU.exists(), "ek_veri.csv yok: önce 05 defteri çalışmalı."
ek = pd.read_csv(EK_YOLU).merge(ek[["dosya", "yol"]], on="dosya", how="left")
assert ek["yol"].notna().all(), "ek_veri.csv ile indirilen veri uyuşmuyor."
print("05'in ek verisi:", ek["bolum"].value_counts().to_dict())

# %% [markdown]
# ## 4) Yeni eklenenler
# **TACO:** sokakta ve doğada çekilmiş atık fotoğrafları. Her etiketli nesnenin çevresinden kare kesilir (nesnenin uzun kenarının 1,3 katı). Karede başka sınıftan büyük bir nesne varsa kesit alınmaz. Aynı fotoğraftan çıkan kesitler hep aynı bölüme düşer.
#
# TACO kesitleri %80/%10/%10 bölünür, öbür yeni görüntüler yalnız eğitime girer.

# %%
# Görüntüyü okur ve 224×224'e küçültür (antialias: kenarlar kırılmaz)
def oku(yol, etiket):
    resim = tf.io.decode_jpeg(tf.io.read_file(yol), channels=3)
    resim = tf.image.resize(resim, (GORUNTU, GORUNTU), method="bilinear", antialias=True)
    return tf.cast(tf.round(tf.clip_by_value(resim, 0.0, 255.0)), tf.uint8), etiket


# Hazır MobileNetV2 ile her görüntünün özetini çıkarır; benzerlik bununla ölçülür
def oznitelik(yollar):
    taban = keras.applications.MobileNetV2(include_top=False, weights=ON_EGITIM, pooling="avg", input_shape=(GORUNTU, GORUNTU, 3))
    ds = (tf.data.Dataset.from_tensor_slices((list(yollar), np.zeros(len(yollar), np.int64)))
          .map(oku, num_parallel_calls=tf.data.AUTOTUNE).batch(64)
          .map(lambda r, e: tf.cast(r, tf.float32) / 127.5 - 1.0).prefetch(tf.data.AUTOTUNE))
    f = taban.predict(ds, verbose=0)
    # Uzunluğu 1 yap: iki özetin çarpımı kosinüs benzerliği olur
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)


def gruplar(f, esik, resim):
    """Benzerliği eşiğin üstündeki ya da aynı fotoğraftan kesilmiş görüntüleri aynı gruba koyar (bağlı bileşenler)."""
    # Başta her görüntü tek başına bir grup
    ata = np.arange(len(f))

    # Görüntünün bağlı olduğu grubun başını bulur
    def kok(i):
        while ata[i] != i:
            ata[i] = ata[ata[i]]
            i = ata[i]
        return i

    # Benzerlikler 1.000'er satır hesaplanır, bellek dolmaz
    for b in range(0, len(f), 1000):
        ii, jj = np.nonzero(f[b:b + 1000] @ f.T >= esik)
        for i, j in zip(ii + b, jj):
            if i < j:
                ata[kok(j)] = kok(i)
    # Aynı fotoğraftan kesilen parçalar da aynı grupta kalsın
    ilk = {}
    for i, ad in enumerate(resim):
        ata[kok(i)] = kok(ilk.setdefault(ad, i))
    return np.array([kok(i) for i in range(len(f))])


# TACO'nun nesne türleri hangi sınıfa karşılık geliyor?
TACO_SINIF = {
    "Plastic": ["Other plastic wrapper", "Crisp packet", "Clear plastic bottle", "Other plastic bottle", "Plastic film",
                "Single-use carrier bag", "Disposable plastic cup", "Disposable food container", "Plastic lid", "Spread tub",
                "Other plastic container", "Squeezable tube", "Tupperware", "Garbage bag", "Polypropylene bag"],
    "Cardboard": ["Other carton", "Corrugated carton", "Meal carton", "Drink carton", "Egg carton", "Pizza box", "Toilet tube"],
    "Glass": ["Glass bottle", "Glass jar", "Glass cup"],
    "Metal": ["Drink can", "Food Can", "Aerosol", "Aluminium foil", "Metal lid", "Scrap metal"],
    "Paper": ["Normal paper", "Paper bag", "Magazine paper", "Wrapping paper", "Tissues"],
    "Food Organics": ["Food waste"], "Textile Trash": ["Shoe"],
}
TACO_EN_COK = {"Plastic film": 40, "Clear plastic bottle": 120, "Drink can": 120}   # ambalaj ve karton öne çıksın, yapraklı zemindeki naylon baskın olmasın


# TACO'yu indirir, dosyanın eksiksiz olduğunu kontrol eder ve açar
def taco_indir():
    kok = DATA_ROOT / "taco"
    if not (kok / "tamam").exists():
        zip_yolu = DATA_ROOT / "TACO.zip"
        print("TACO indiriliyor (2,7 GB)...")
        for bekle in (15, 60, 180, None):   # Zenodo ara sıra 504 veriyor
            try:
                # İndirirken dosyanın özetini (MD5) de hesapla
                ozet = hashlib.md5()
                with urllib.request.urlopen(TACO_URL, timeout=120) as y, open(zip_yolu, "wb") as f:
                    while parca := y.read(1 << 22):
                        f.write(parca)
                        ozet.update(parca)
                # Boyut tuttuysa tamam, tutmadıysa yeniden dene
                if zip_yolu.stat().st_size == TACO_BOYUT:
                    break
                raise OSError("dosya yarım indi")
            except OSError as hata:
                if bekle is None:
                    raise
                print(f"  indirme kesildi ({hata}), {bekle} sn sonra yeniden denenecek")
                time.sleep(bekle)
        assert zip_yolu.stat().st_size == TACO_BOYUT and ozet.hexdigest() == TACO_MD5, "TACO.zip eksik indi, hücreyi yeniden çalıştırın."
        # Yalnız fotoğrafları ve etiket dosyasını çıkar
        with zipfile.ZipFile(zip_yolu) as z:
            for ad in z.namelist():
                parca = Path(ad).parts
                if ad.startswith("TACO/data/") and ".." not in parca and (ad.lower().endswith(".jpg") or ad == "TACO/data/annotations.json"):
                    z.extract(ad, kok)
        zip_yolu.unlink()
        (kok / "tamam").touch()
    return kok / "TACO" / "data"


def taco_kesitleri(kok):
    """Etiketli nesnelerin çevresinden kare kesitler: dosya, kaynak, klasör, sınıf, resim, yol."""
    # Etiket dosyası: her fotoğrafta hangi nesne nerede?
    veri = json.loads((kok / "annotations.json").read_text(encoding="utf-8"))
    ad = {k["id"]: k["name"] for k in veri["categories"]}
    sinif = {a: c for c, adlar in TACO_SINIF.items() for a in adlar}
    assert set(sinif) <= set(ad.values()), set(sinif) - set(ad.values())
    etiket = {}
    for e in veri["annotations"]:
        etiket.setdefault(e["image_id"], []).append(e)
    aday = {}
    # Her fotoğraftaki her etiketli nesneye bak
    for resim in sorted(veri["images"], key=lambda i: i["file_name"]):
        G, Y = resim["width"], resim["height"]
        for e in etiket.get(resim["id"], []):
            # Nesnenin kutusu: sol üst köşe, genişlik ve yükseklik
            x, y, g, h = e["bbox"]
            tur = ad[e["category_id"]]
            if tur not in sinif or max(g, h) < TACO_EN_KISA:
                continue
            # Nesnenin çevresinden biraz pay bırakarak kare kes; kare fotoğrafın dışına taşmasın
            k = min(1.3 * max(g, h), G, Y)
            sol = float(np.clip(x + g / 2 - k / 2, 0, G - k))
            ust = float(np.clip(y + h / 2 - k / 2, 0, Y - k))
            # Karede başka sınıftan büyük bir nesne varsa bu kesiti alma
            karisik = False
            for d in etiket[resim["id"]]:
                if d is e or sinif.get(ad[d["category_id"]]) == sinif[tur]:
                    continue
                dx, dy, dg, dh = d["bbox"]
                ortak = max(0, min(sol + k, dx + dg) - max(sol, dx)) * max(0, min(ust + k, dy + dh) - max(ust, dy))
                karisik |= ortak > 0.25 * g * h
            if not karisik:
                aday.setdefault(tur, []).append((resim, e["id"], (sol, ust, sol + k, ust + k)))
    # Çok sık geçen türlerden yalnız bir kısmını al
    rng = np.random.default_rng(SEED)
    secilen = {}
    for tur in sorted(aday):
        for i in rng.permutation(len(aday[tur]))[:TACO_EN_COK.get(tur, 10 ** 6)]:
            resim, no, kutu = aday[tur][i]
            secilen.setdefault(resim["file_name"], (resim, []))[1].append((tur, no, kutu))
    satir, atlanan = [], 0
    for dosya in sorted(secilen):
        resim, parcalar = secilen[dosya]
        # Fotoğrafı aç; boyutu etiket dosyasındakiyle tutmuyorsa atla
        with Image.open(kok / dosya) as im:
            if im.size != (resim["width"], resim["height"]):
                im = ImageOps.exif_transpose(im)
            if im.size != (resim["width"], resim["height"]):
                atlanan += len(parcalar)
                continue
            im = im.convert("RGB")
        # Seçilen nesneleri kes, 224×224'e küçültüp kaydet
        for tur, no, kutu in parcalar:
            ad_ = f"taco/{sinif[tur]}/{tur}_{no}.jpg".replace(" ", "_")
            yol = EK_DIR / ad_
            yol.parent.mkdir(parents=True, exist_ok=True)
            im.crop(tuple(int(round(v)) for v in kutu)).resize((GORUNTU, GORUNTU), Image.BILINEAR).save(yol, quality=95)
            satir.append((ad_, "taco", tur, sinif[tur], dosya, str(yol)))
    print(f"TACO kesiti: {len(satir)}, boyutu tutmadığı için atlanan: {atlanan}")
    return pd.DataFrame(satir, columns=["dosya", "kaynak", "klasor", "sinif", "resim", "yol"])


def hedefli_ekler(tum_ek, ev_kok, var_olan):
    """Cam ve karton için 05'te kullanılmamış görüntüler (yalnız eğitime girer)."""
    rng = np.random.default_rng(SEED + 1)
    # Garbage Dataset'ten cam ve karton
    t = tum_ek[(tum_ek["kaynak"] == "garbage") & tum_ek["sinif"].isin(["Glass", "Cardboard"])].copy()
    satir = [("garbage", k, s, h) for k, s, h in zip(t["klasor"], t["sinif"], t["ham_yol"])]
    # Ev atığı setinin stüdyo fotoğraflarından karton ambalaj ve cam kozmetik şişesi
    for df_ in sorted(p for p in ev_kok.rglob("default") if p.is_dir()):
        ad = df_.parent.name.lower().replace(" ", "_")
        if "cardboard_packaging" in ad or "glass_cosmetic" in ad:
            satir += [("evatigi_studyo", df_.parent.name, ev_sinifi(df_.parent.name), str(f)) for f in sorted(df_.iterdir()) if f.suffix.lower() in UZANTI]
    y = pd.DataFrame(satir, columns=["kaynak", "klasor", "sinif", "ham_yol"])
    y["dosya"] = [f"{k}/{s}/{Path(kl).name}_{Path(h).stem}.jpg".replace(" ", "_") for k, s, kl, h in zip(y["kaynak"], y["sinif"], y["klasor"], y["ham_yol"])]
    # 05'te kullanılanları çıkar; cam ve kartondan en fazla 400'er, stüdyo fotoğraflarının hepsini al
    y = y[~y["dosya"].isin(var_olan)].drop_duplicates("dosya")
    y = y.iloc[rng.permutation(len(y))]
    y = pd.concat([y[y["kaynak"] == "garbage"].groupby("sinif").head(EK_CAM_KARTON), y[y["kaynak"] != "garbage"]]).reset_index(drop=True)
    y["yol"] = [str(EK_DIR / d) for d in y["dosya"]]
    y = y[[kare_224(h, Path(p)) for h, p in zip(y["ham_yol"], y["yol"])]].reset_index(drop=True)
    y["resim"] = y["dosya"]
    return y[["dosya", "kaynak", "klasor", "sinif", "resim", "yol"]]


def ek_bol(ek):
    """Kaynak ve sınıf içinde, grupları bölmeden yaklaşık %80/%10/%10."""
    rng = np.random.default_rng(SEED)
    # bir grup birden çok sınıfa ya da kaynağa yayılıyorsa tamamı eğitime gider
    karisik = ek.groupby("grup")[["kaynak", "sinif"]].transform("nunique").max(axis=1).to_numpy() > 1
    bolum = np.full(len(ek), "train", dtype=object)
    for _, g in ek[~karisik].groupby(["kaynak", "sinif"], sort=True):
        # Doğrulama ve teste yüzde onar; kalanı eğitimde
        hedef = {"test": round(0.10 * len(g)), "val": round(0.10 * len(g))}
        boy = g.groupby("grup").size()
        # Grupları rastgele sırayla yerleştir; sığmayan grup eğitimde kalır
        for grup in rng.permutation(boy.index.to_numpy()):
            for b in ("test", "val"):
                if boy[grup] <= hedef[b]:
                    bolum[g.index[g["grup"] == grup]] = b
                    hedef[b] -= boy[grup]
                    break
    return bolum


# Bu defterde eklenen görüntüler: TACO kesitleri ve hedefli ekler
yeni = pd.concat([taco_kesitleri(taco_indir()), hedefli_ekler(tum_ek, ev_kok, set(pd.read_csv(EK_YOLU)["dosya"]))], ignore_index=True)
# Bölme daha önce yapıldıysa aynısını kullan
if EK3_YOLU.exists():
    yeni = pd.read_csv(EK3_YOLU).merge(yeni[["dosya", "yol"]], on="dosya", how="left")
    assert yeni["yol"].notna().all(), "ek_veri_v3.csv ile indirilen veri uyuşmuyor. Dosyayı silip yeniden çalıştırın."
    print("Kayıtlı ek_veri_v3.csv kullanıldı")
else:
    # Yeni görüntülerin ve var olan doğrulama/test görüntülerinin özetleri
    f_yeni = oznitelik(yeni["yol"])
    f_dis = oznitelik(list(df.loc[df["bolum"] != "train", "yol"]) + list(ek.loc[ek["bolum"] != "train", "yol"]))
    # Sızıntı önlemi: doğrulama ya da teste çok benzeyen yeni görüntüler atılır
    cakisan = (f_yeni @ f_dis.T).max(axis=1) >= BENZERLIK
    print(f"Var olan doğrulama/test görüntüsüne çok benzediği için atılan: {int(cakisan.sum())}")
    yeni, f_yeni = yeni[~cakisan].reset_index(drop=True), f_yeni[~cakisan]
    # Benzerleri grupla
    yeni["grup"] = gruplar(f_yeni, BENZERLIK, yeni["resim"])
    # TACO dışındaki yeni görüntüler ve onlara benzeyen TACO kesitleri yalnız eğitime girer
    yeni["bolum"] = ek_bol(yeni)
    yalniz_egitim = set(yeni.loc[yeni["kaynak"] != "taco", "grup"])
    yeni.loc[yeni["grup"].isin(yalniz_egitim), "bolum"] = "train"
    yeni[["dosya", "kaynak", "klasor", "sinif", "grup", "bolum"]].to_csv(EK3_YOLU, index=False, encoding="utf-8")
# Hiçbir grup iki sete düşmemiş olmalı
assert (yeni.groupby("grup")["bolum"].nunique() == 1).all()
goster(yeni.pivot_table(index="sinif", columns=["kaynak", "bolum"], values="dosya", aggfunc="count", fill_value=0))

# Telefon fotoğrafları (yalnız eğitim)
tel_kok = DATA_ROOT / "telefon_egitim"
with zipfile.ZipFile(TELEFON_ZIP) as z:
    assert all(".." not in Path(a).parts and not a.startswith("/") for a in z.namelist())
    z.extractall(tel_kok)
telefon = pd.read_csv(tel_kok / "etiketler.csv")
telefon["yol"] = [str(tel_kok / d) for d in telefon["dosya"]]
telefon["kaynak"], telefon["bolum"] = "telefon", "train"
assert set(telefon["sinif"]) <= set(SINIFLAR) and all(Path(y).exists() for y in telefon["yol"])
print("Telefon fotoğrafı:", telefon["sinif"].value_counts().to_dict())

# Her kaynak ve sınıftan rastgele 6 örnek: etiketler doğru mu, gözle bakmak için
rng = np.random.default_rng(SEED)
satirlar = [(k, s) for k in ("taco", "garbage", "evatigi_studyo") for s in SINIFLAR if ((yeni["kaynak"] == k) & (yeni["sinif"] == s)).any()]
fig, axes = plt.subplots(len(satirlar), 6, figsize=(9, 1.55 * len(satirlar)), squeeze=False)
for r, (k, s) in enumerate(satirlar):
    # Bu kaynak ve sınıftan rastgele 6 görüntü
    yol = yeni.loc[(yeni["kaynak"] == k) & (yeni["sinif"] == s), "yol"].to_numpy()
    sec = rng.permutation(yol)[:6]
    for j in range(6):
        axes[r][j].axis("off")
        if j < len(sec):
            axes[r][j].imshow(Image.open(sec[j]))
    axes[r][0].set_title(f"{k}: {TR[s]}", fontsize=7, loc="left")
fig.tight_layout()
kaydet(fig, "06_yeni_veri_ornekleri.png")

# %% [markdown]
# ## 5) Veri hattı
# Veri artırma 04 defterindekiyle aynı ve yalnız eğitimde uygulanır. Erken durdurma, RealWaste, 05'in ek verisi ve TACO'nun birleşik doğrulama setine bakar.

# %%
# Bütün kaynakları tek listede birleştir; telefon fotoğrafları 4 kez girer
df["kaynak"] = "realwaste"
SUTUN = ["yol", "sinif", "bolum", "kaynak"]
hepsi = pd.concat([df[SUTUN], ek[SUTUN], yeni[SUTUN]] + [telefon[SUTUN]] * TELEFON_TEKRAR, ignore_index=True)
# Liste kaynak ve sınıf sırasıyla geliyor; baştan karıştırılır (aşağıdaki shuffle yalnız 4000'lik pencereyle karıştırır)
egitim = hepsi[hepsi["bolum"] == "train"].sample(frac=1, random_state=SEED).reset_index(drop=True)
# Az örnekli sınıfın hatası daha pahalı olsun: ağırlık = toplam / (9 × o sınıfın sayısı)
y_egitim = egitim["sinif"].map(SINIF_NO).to_numpy().astype(np.int64)
sayim = np.bincount(y_egitim, minlength=N_SINIF)
assert (sayim > 0).all(), "Eğitimde boş sınıf var"
SINIF_AGIRLIK = {i: float(len(y_egitim) / (N_SINIF * n)) for i, n in enumerate(sayim)}
print(f"Eğitim: {len(egitim)} görüntü", egitim["kaynak"].value_counts().to_dict())
print("Sınıf ağırlıkları:", {TR[c]: round(SINIF_AGIRLIK[i], 2) for c, i in SINIF_NO.items()})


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


# Bir listedeki görüntüleri ve etiketlerini belleğe alır
def diziye_al(tablo):
    y = tablo["sinif"].map(SINIF_NO).to_numpy().astype(np.int64)
    ds = tf.data.Dataset.from_tensor_slices((tablo["yol"].to_list(), y)).map(oku, num_parallel_calls=tf.data.AUTOTUNE).batch(256)
    return np.concatenate([r.numpy() for r, _ in ds]), y


t0 = time.time()
# Doğrulama ve test; RealWaste, ek veri ve TACO için ayrı tutulur
KUME = {}   # (bölüm, "realwaste" | "ek" | "taco") -> (X, y)
for b in ("val", "test"):
    KUME[b, "realwaste"] = diziye_al(hepsi[(hepsi["bolum"] == b) & (hepsi["kaynak"] == "realwaste")])
    KUME[b, "ek"] = diziye_al(hepsi[(hepsi["bolum"] == b) & hepsi["kaynak"].isin(["garbage", "evatigi"])])
    KUME[b, "taco"] = diziye_al(hepsi[(hepsi["bolum"] == b) & (hepsi["kaynak"] == "taco")])
# Erken durdurma üçünün birleşimine bakar
X_VAL = np.concatenate([KUME["val", k][0] for k in ("realwaste", "ek", "taco")])
Y_VAL = np.concatenate([KUME["val", k][1] for k in ("realwaste", "ek", "taco")])
print({f"{b} {k}": len(y) for (b, k), (_, y) in KUME.items()}, f"| {time.time() - t0:.0f} sn")

# Görüntüler bellekte önbelleğe alınır (~150 KB × görüntü sayısı)
TEMEL = (tf.data.Dataset.from_tensor_slices((egitim["yol"].to_list(), y_egitim))
         .map(oku, num_parallel_calls=tf.data.AUTOTUNE).cache())
# Önbellek yarım kalmasın diye önce bir kez baştan sona okunur
assert sum(1 for _ in TEMEL.batch(256)) == int(np.ceil(len(egitim) / 256))


# Eğitim akışı: karıştır, artır, 32'şerli gruplar hâlinde ver
def egitim_seti():
    return (TEMEL.shuffle(4000, seed=SEED, reshuffle_each_iteration=True)
            .map(lambda r, e: (artir(r), e), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH).prefetch(tf.data.AUTOTUNE))


# Doğrulama akışı: artırma yok, görüntüler olduğu gibi
def dogrulama_seti():
    return (tf.data.Dataset.from_tensor_slices((X_VAL, Y_VAL)).batch(BATCH)
            .map(lambda r, e: (tf.cast(r, tf.float32), e)).prefetch(tf.data.AUTOTUNE))

# %% [markdown]
# ## 6) Modelleri eğit
# Mimari ve tarif 04 defteriyle aynı: önce taban donuk 20 tura kadar, sonra tabanın son %30'u açık 25 tura kadar. Tek fark eğitim verisi.

# %%
def model_kur(ad, agirlik=None):
    """04 defterindeki yapının aynısı; kayıtlı ağırlıklar bu yapıya yüklenir."""
    # Giriş: 224×224 piksel, 3 renk kanalı, 0-255 arası değerler
    girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
    # Hazır ağ: kendi sınıflandırma katmanı alınmaz, ölçekleme ağın içinde
    taban = getattr(keras.applications, ad)(include_top=False, weights=agirlik, input_shape=(GORUNTU, GORUNTU, 3),
                                            include_preprocessing=True)
    # Taban donuk: ağırlıkları şimdilik değişmez
    taban.trainable = False
    y = taban(girdi, training=False)
    # Her kanalın ortalamasını al: harita tek satır sayıya iner
    y = layers.GlobalAveragePooling2D(name="ust_gap")(y)
    # Dropout: eğitimde sayıların %30'unu rastgele kapat, ezberi azaltır
    y = layers.Dropout(0.3, name="ust_dropout")(y)
    # 9 sınıfın puanı; softmax bunları toplamı 1 olan olasılıklara çevirir
    logit = layers.Dense(N_SINIF, name="logit")(y)
    return keras.Model(girdi, layers.Softmax(name="olasilik")(logit), name=ad), taban


# Modeli verilen öğrenme oranıyla eğitir, her turun sonucunu döndürür
def egit(model, lr, epoch, sabir, lr_azalt=False):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # Erken durdurma: doğrulama kaybı birkaç tur düşmezse dur, en iyi turun ağırlıklarına dön
    geri = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=sabir, restore_best_weights=True)]
    # İlerleme durunca öğrenme oranını yarıya indir
    if lr_azalt:
        geri.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6))
    # Eğitim burada; az örnekli sınıfın hatası daha pahalı
    g = model.fit(egitim_seti(), validation_data=dogrulama_seti(), epochs=epoch, class_weight=SINIF_AGIRLIK, callbacks=geri, verbose=2)
    return {k: [float(v) for v in g.history[k]] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}


# Ağ daha önce eğitildiyse yükler, yoksa iki aşamada eğitir
def egit_ya_da_yukle(ad):
    agirlik_yolu = MODEL_DIR / f"v3_{ad}{SON_EK}.weights.h5"
    bilgi_yolu = MODEL_DIR / f"v3_{ad}{SON_EK}_bilgi.json"
    # Kayıtlı ağırlık varsa yeniden eğitme
    if agirlik_yolu.exists() and bilgi_yolu.exists() and not YENIDEN_EGIT:
        model, _ = model_kur(ad)
        model.load_weights(str(agirlik_yolu))
        print(f"{ad}: kayıtlı v3 ağırlıkları yüklendi")
        return model, json.loads(bilgi_yolu.read_text(encoding="utf-8"))
    print(f"===== {ad} eğitiliyor =====")
    # Her ağ aynı tohumla başlar
    keras.utils.set_random_seed(SEED)
    model, taban = model_kur(ad, ON_EGITIM)
    t0 = time.time()
    # 1. aşama: taban donuk, yalnız yeni katman öğrenir (öğrenme oranı 0,001)
    g1 = egit(model, TARIF["lr_bas"], TARIF["epoch_bas"], TARIF["sabir_bas"])
    # 2. aşama (ince ayar): ağın son %30'u açılır, öğrenme oranı 0,0001'e iner
    taban.trainable = True
    kesim = int(len(taban.layers) * (1 - TARIF["acik_oran"]))
    for i, katman in enumerate(taban.layers):
        katman.trainable = i >= kesim and not isinstance(katman, layers.BatchNormalization)
    g2 = egit(model, TARIF["lr_ince"], TARIF["epoch_ince"], TARIF["sabir_ince"], lr_azalt=True)
    # Eğrileri ve süreyi sakla, ağırlıkları Drive'a kaydet
    bilgi = {"gecmis": {k: g1[k] + g2[k] for k in g1}, "asama1_tur": len(g1["loss"]), "asama2_tur": len(g2["loss"]),
             "sure_sn": time.time() - t0, "egitim_goruntu": len(egitim)}
    model.save_weights(str(agirlik_yolu))
    bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False), encoding="utf-8")
    print(f"{ad}: {bilgi['asama1_tur']}+{bilgi['asama2_tur']} tur, {bilgi['sure_sn'] / 60:.1f} dk, kaydedildi")
    return model, bilgi


# İki ağı sırayla eğit
YENI, BILGI = {}, {}
for ad in UYELER:
    YENI[ad], BILGI[ad] = egit_ya_da_yukle(ad)

# Eğitim eğrileri: solda doğruluk, sağda kayıp
fig, axes = plt.subplots(len(UYELER), 2, figsize=(13, 4.2 * len(UYELER)), squeeze=False)
for satir, ad in zip(axes, UYELER):
    g = BILGI[ad]["gecmis"]
    tur = np.arange(1, len(g["loss"]) + 1)
    # Yeşil eğitim, turuncu doğrulama; kesikli çizgi ince ayarın başladığı yer
    for ax, anahtar, birim in ((satir[0], "accuracy", "Doğruluk"), (satir[1], "loss", "Kayıp")):
        ax.plot(tur, g[anahtar], color="#2E7D4F", lw=2, label="eğitim (artırmalı)")
        ax.plot(tur, g["val_" + anahtar], color="#D9822B", lw=2, label="doğrulama (RealWaste + ek + TACO)")
        ax.axvline(BILGI[ad]["asama1_tur"] + 0.5, color="#777", ls="--", lw=1, label="ince ayar başlıyor")
        ax.set_title(f"{ad} (ikinci tur): {birim.lower()}")
        ax.set_xlabel("Tur (epoch)")
        ax.set_ylabel(birim)
        ax.legend(fontsize=8)
fig.tight_layout()
kaydet(fig, "06_egriler.png")

# %% [markdown]
# ## 7) Üç modelin karşılaştırması
# **eski:** 04 defteri (uygulamadaki). **v2:** 05 defteri. **v3:** bu defter. Üçü de aynı iki ağın olasılık ortalaması, aynı görüntülerde ölçülür.

# %%
# Kayıtlı ağırlıklardan bir sürümün iki ağını kurar
def yukle(kalip):
    uyeler = {}
    for ad in UYELER:
        uyeler[ad], _ = model_kur(ad)
        uyeler[ad].load_weights(str(MODEL_DIR / kalip.format(ad)))
    return uyeler


# Üç sürüm: ilk topluluk (04), v2 (05) ve bu defterde eğitilen v3
MODELLER = {"eski": yukle("aday_{}.weights.h5"), "v2": yukle("v2_{}.weights.h5"), "v3": YENI}


# Topluluk: iki ağın olasılıklarının ortalaması
def olasilik(uyeler, X):
    return np.mean([m.predict(X.astype(np.float32), batch_size=32, verbose=0) for m in uyeler.values()], axis=0)


# Doğruluk, macro F1 ve güveni 0,6'nın üstünde kalan tahminler
def olc(y, p):
    t, g = p.argmax(1), p.max(1)
    emin = g >= 0.6
    var = np.unique(y)   # ek sette olmayan sınıflar (bitki) ortalamaya sıfır olarak girmesin
    return {"n": int(len(y)), "dogruluk": float(accuracy_score(y, t)),
            "macro_f1": float(f1_score(y, t, average="macro", labels=var, zero_division=0)),
            "emin_orani": float(emin.mean()), "emin_olanlarda_dogruluk": float((t[emin] == y[emin]).mean()) if emin.any() else None}


# Üç sürümü aynı görüntülerde ölç
P, SONUC = {}, {}
for surum, uyeler in MODELLER.items():
    for (b, k), (X, y) in KUME.items():
        P[surum, b, k] = olasilik(uyeler, X)
        SONUC[f"{surum} | {b} | {k}"] = olc(y, P[surum, b, k])
goster(pd.DataFrame(SONUC).T.round(4))

# Bir sürümün doğrulama setindeki macro F1'i
def val_f1(surum, kume):
    return SONUC[f"{surum} | val | {kume}"]["macro_f1"]


# Önceden yazılan aday olma koşulu: yalnız doğrulama setlerine bakılır
KOSUL = {"realwaste_kayip_eskiye_gore": val_f1("eski", "realwaste") - val_f1("v3", "realwaste"),
         "ek_kayip_v2ye_gore": val_f1("v2", "ek") - val_f1("v3", "ek"),
         "taco_kazanc_v2ye_gore": val_f1("v3", "taco") - val_f1("v2", "taco")}
GECTI = bool(KOSUL["realwaste_kayip_eskiye_gore"] <= IZIN_VERILEN_KAYIP and KOSUL["ek_kayip_v2ye_gore"] <= IZIN_EK_KAYIP
             and KOSUL["taco_kazanc_v2ye_gore"] > 0)
print({k: round(v, 3) for k, v in KOSUL.items()})
print("KOŞUL SAĞLANDI: v3 aday" if GECTI else "KOŞUL SAĞLANMADI")

# Yeni modelin sınıf başına sonucu ve karışıklık matrisi (üç test setinde)
RAPOR = {}
fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
etiketler = [TR[c] for c in SINIFLAR]
for ax, k in zip(axes, ("realwaste", "ek", "taco")):
    # Gerçek sınıflar ve v3'ün tahminleri
    y, t = KUME["test", k][1], P["v3", "test", k].argmax(1)
    kes, duy, f, n = precision_recall_fscore_support(y, t, labels=range(N_SINIF), zero_division=0)
    RAPOR[k] = pd.DataFrame({"kesinlik": kes, "duyarlılık": duy, "F1": f, "test görüntüsü": n}, index=etiketler).round(3)
    print(f"v3, test ({k}):")
    goster(RAPOR[k])
    # Karışıklık matrisi: satır gerçek sınıf, sütun tahmin
    sayi = confusion_matrix(y, t, labels=range(N_SINIF)).astype(float)
    cm = sayi / np.maximum(sayi.sum(1, keepdims=True), 1)
    ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    # Hücrelere oranları yaz (çok küçükleri boş bırak)
    for i in range(N_SINIF):
        for j in range(N_SINIF):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(N_SINIF), etiketler, rotation=45, ha="right")
    ax.set_yticks(range(N_SINIF), etiketler)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(f"v3, {dict(realwaste='RealWaste', ek='ek veri', taco='TACO')[k]} testi: doğruluk {SONUC[f'v3 | test | {k}']['dogruluk']:.3f}", fontsize=9)
fig.tight_layout()
kaydet(fig, "06_karisiklik.png")

# %% [markdown]
# ## 8) TFLite
# Dosya adları ve girdi biçimi eskisiyle aynı, yalnız klasör farklı (`mobil_v3`). Koşul sağlanmasa da çevrilir.

# %%
# İki ağı tek modelde birleştir: aynı görüntü ikisine girer, olasılıkların ortalaması çıkar
girdi = keras.Input((GORUNTU, GORUNTU, 3), name="goruntu")
MOBIL_MODEL = keras.Model(girdi, layers.Average(name="ortalama")([m(girdi) for m in YENI.values()]), name="topluluk_v3")
# TFLite'a çevir; float16: her ağırlık 16 bit, dosya yarıya iner
klasor = tempfile.mkdtemp(prefix="savedmodel_")
MOBIL_MODEL.export(klasor)
donusturucu = tf.lite.TFLiteConverter.from_saved_model(klasor)
donusturucu.optimizations = [tf.lite.Optimize.DEFAULT]
donusturucu.target_spec.supported_types = [tf.float16]
bayt = donusturucu.convert()
(MOBIL_DIR / "model_float16.tflite").write_bytes(bayt)

# TFLite dosyasını çalıştıran yorumlayıcı
try:
    Yorumlayici = tf.lite.Interpreter
except AttributeError:
    import subprocess

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ai-edge-litert"], check=True)
    from ai_edge_litert.interpreter import Interpreter as Yorumlayici
# Dosyayı aç, giriş ve çıkış biçimini doğrula
yorum = Yorumlayici(model_content=bayt)
yorum.allocate_tensors()
giris, cikis = yorum.get_input_details()[0], yorum.get_output_details()[0]
assert list(giris["shape"]) == [1, GORUNTU, GORUNTU, 3] and list(cikis["shape"]) == [1, N_SINIF]
# Çeviri sonucu bozmuş mu? 100 test görüntüsünde Keras ile karşılaştır
P_lite = []
for resim in KUME["test", "realwaste"][0][:100]:
    yorum.set_tensor(giris["index"], resim[None].astype(np.float32))
    yorum.invoke()
    P_lite.append(yorum.get_tensor(cikis["index"])[0].copy())
P_lite, P_keras = np.array(P_lite), P["v3", "test", "realwaste"][:100]
TFLITE = {"boyut_mb": len(bayt) / 1e6, "keras_ile_ayni_sinif": float((P_lite.argmax(1) == P_keras.argmax(1)).mean()),
          "en_buyuk_olasilik_farki": float(np.abs(P_lite - P_keras).max())}
print("TFLite float16:", TFLITE)

# Uygulamanın okuyacağı iki dosya: sınıf sırası ve model bilgisi
t_rw = SONUC["v3 | test | realwaste"]
(MOBIL_DIR / "labels.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
# Modelin kimliği: giriş ve çıkış biçimi, sınıflar, kutu renkleri ve güven eşiği
(MOBIL_DIR / "model_bilgisi.json").write_text(json.dumps({
    "model": "Topluluk: ConvNeXtTiny + EfficientNetV2B0 (ek veri ve telefon fotoğraflarıyla)",
    "secim": "doğrulama setlerine göre (06_telefon_ve_ambalaj)",
    "test": {"dogruluk": t_rw["dogruluk"], "macro_f1": t_rw["macro_f1"]},
    "dosyalar": {"float16": "model_float16.tflite", "etiketler": "labels.txt"},
    "giris": {"boyut": [1, GORUNTU, GORUNTU, 3], "tur": "float32", "deger_araligi": "0-255, RGB sırası",
              "kucultme": "bilinear (eğitimde antialias açık)", "normalizasyon": "modelin içinde, uygulama ek işlem yapmaz"},
    "cikis": {"boyut": [1, N_SINIF], "anlam": "softmax olasılıkları, labels.txt sırasıyla"},
    "siniflar": [{"ad": c, "tr": TR[c], "kutu": KUTU[c]} for c in SINIFLAR],
    "onerilen_guven_esigi": 0.6,
    "guven_esigi_0_6": {"kapsam": t_rw["emin_orani"], "ustundekilerin_dogrulugu": t_rw["emin_olanlarda_dogruluk"]},
}, ensure_ascii=False, indent=2), encoding="utf-8")

# %% [markdown]
# ## 9) Sonuçları kaydet

# %%
# Ayarları ve bütün sonuçları tek dosyada sakla
(OUT_DIR / f"sonuclar_v3{SON_EK}.json").write_text(json.dumps({
    "tarih": time.strftime("%Y-%m-%d %H:%M"),
    "surumler": {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__},
    "tarif": TARIF, "en_cok": EN_COK, "benzerlik": BENZERLIK,
    "egitim_kaynak": egitim["kaynak"].value_counts().to_dict(),
    "egitim_sinif": egitim["sinif"].value_counts().to_dict(),
    "adaylar": {ad: {k: v for k, v in b.items() if k != "gecmis"} for ad, b in BILGI.items()},
    "sonuc": SONUC, "kosul": KOSUL | {"saglandi": GECTI}, "telefon_tekrar": TELEFON_TEKRAR,
    "yeni_sinif": {k: r.to_dict(orient="index") for k, r in RAPOR.items()}, "tflite": TFLITE,
}, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
print("BİTTİ. Drive'daki DersProje/ciktilar/mobil_v3 klasörü hazır.")
