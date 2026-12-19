# %% [markdown]
# # 02 · Veri kalitesi, ön işleme ve klasik temel yöntem
#
# Bu defter iki işi yapar:
#
# **Bölüm A (Soru 1, kalite ve ön işleme):** Her görüntünün parlaklığı, kontrastı, keskinliği ve gürültüsü ölçülür ve grafiklerle gösterilir. Kullanılabilecek ön işleme adımları örnek görüntülerde gösterilir: yeniden boyutlandırma, renk uzayı, normalizasyon, histogram eşitleme, filtreleme.
#
# **Bölüm B (Soru 2, temel yöntem):** Derin öğrenmeye karşılaştırma noktası olarak klasik bir yöntem kurulur:
# - Öznitelikler: **HOG** (kenar yönleri) ve **HSV renk histogramı**
# - Sınıflandırıcı: **SVM**
#
# Öznitelik ve ön işleme seçimleri yalnızca doğrulama setinde yapılır. **Test seti yalnız en sonda, bir kez** kullanılır.
#
# **Girdi:** `ciktilar/splits.csv`. Bu dosya 01 defterinde üretildi. Colab'da Drive'daki `DersProje/ciktilar` klasöründe olmalı.
#
# **Çıktılar** (`ciktilar/` klasörü):
# - `kalite_olcumleri.csv`
# - `sonuclar_klasik.json`: sonraki derin öğrenme modelleriyle karşılaştırma tablosu için
# - `sekiller/02_*.png`
#
# **Colab'da çalıştırma:** Çalışma zamanı → Tümünü çalıştır. GPU gerekmez. İlk çalıştırma 10-15 dakika sürer.

# %%
# 1) Ayarlar
# Standart kütüphaneler
import json
import random
import re
import sys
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

import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")
# OpenCV: görüntü işleme kütüphanesi
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# Tohum sabit: rastgele seçimler her çalıştırmada aynı çıkar
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DRIVE_KULLAN = True  # Colab'da çıktılar Google Drive'a yazılsın mı?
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

# Veri, şekil ve öznitelik klasörleri; yoksa oluşturulur
DATA_DIR = DATA_ROOT / "realwaste" / "RealWaste"
FIG_DIR = OUT_DIR / "sekiller"
OZ_DIR = OUT_DIR / "klasik_oznitelikler"  # öznitelik önbelleği
for d in (DATA_ROOT, OUT_DIR, FIG_DIR, OZ_DIR):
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

# Klasik yöntemin ayarları
HOG_BOYUT = 128                                     # HOG için görüntü 128×128 griye indirilir
HOG_HUCRE, HOG_BLOK, HOG_YON = 16, 2, 9             # 16×16 piksel hücre, 2×2 hücrelik blok, 9 yön kutusu
OZNITELIK_SURUMU = "v2-numpy-hog"                   # önbellek anahtarı: öznitelik kodu değişirse önbellek yenilenir
HSV_KUTU = (32, 16, 16)                             # H, S, V kanalları için histogram kutu sayısı
ON_ISLEME_SECENEKLERI = ("yok", "clahe", "median")  # Deney 2'de karşılaştırılır
C_DEGERLERI = (0.3, 1, 3, 10, 30, 100)              # Deney 3'te karşılaştırılır
C_VARSAYILAN = 10                                   # Deney 1 ve 2'de kullanılır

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


def oku(yol):
    """Görüntüyü BGR olarak okur (Windows'ta Türkçe karakterli yollarda da çalışır)."""
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


# OpenCV renkleri mavi-yeşil-kırmızı sırasıyla tutar; göstermek için RGB'ye çevirir
def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


print(f"Ortam: {'Colab' if IN_COLAB else 'yerel'} | OpenCV {cv2.__version__} | çıktılar: {OUT_DIR}")

# %% [markdown]
# ## 2) Veri ve bölme dosyası
# Veri yoksa UCI'dan indirilir (01 defterindekiyle aynı kod). Sonra `splits.csv` okunur. Bütün deneyler bu dosyadaki eğitim, doğrulama ve test ayrımıyla yapılır.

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
y = df["sinif"].map({c: i for i, c in enumerate(SINIFLAR)}).to_numpy()
# Hangi görüntü hangi sette?
bolum = df["bolum"].to_numpy()
EGITIM, DOGRULAMA, TEST = bolum == "train", bolum == "val", bolum == "test"
print(f"Veri tamam: {len(df)} görüntü | eğitim {EGITIM.sum()}, doğrulama {DOGRULAMA.sum()}, test {TEST.sum()}")

# %% [markdown]
# # Bölüm A · Veri kalitesi ve ön işleme (Soru 1)
# ## 3) Kalite ölçümleri
# Her görüntü için şunlar ölçülür:
# - **Parlaklık:** gri seviyenin ortalaması (0-255).
# - **Kontrast:** gri seviyenin standart sapması.
# - **Keskinlik:** Laplacian varyansı. Düşükse görüntü bulanık olabilir, ama düz yüzeyli nesnelerde de düşük çıkar.
# - **Gürültü:** Immerkær yöntemiyle tahmin edilen gürültü standart sapması.
# - **Patlama oranı:** çok karanlık (≤5) ve çok parlak (≥250) piksellerin oranı.
#
# Format, çözünürlük, kanal sayısı ve EXIF (kamera bilgisi) de sayılır.

# %%
# Gürültü tahmininde kullanılan filtre (Immerkær, 1996)
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


# Bir görüntünün kalite ölçülerini hesaplar
def kalite(yol):
    bgr = oku(yol)
    # Ölçüler gri görüntüde hesaplanır
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gri.shape
    # Gürültü: filtre, komşu pikseller arasındaki küçük oynamaları yakalar
    gurultu = (np.abs(cv2.filter2D(gri, -1, IMMERKAER)[1:-1, 1:-1]).sum()
               * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))
    # Dosya biçimi nedir, kamera bilgisi (EXIF) var mı?
    with Image.open(yol) as im:
        exif = len(im.getexif())
        bicim = im.format
    return {"genislik": w, "yukseklik": h, "kanal": bgr.shape[2], "bicim": bicim, "exif": exif,
            # Parlaklık: ortalama. Kontrast: standart sapma. Keskinlik: kenar filtresinin (Laplacian) varyansı
            "parlaklik": gri.mean(), "kontrast": gri.std(), "keskinlik": cv2.Laplacian(gri, cv2.CV_64F).var(),
            "gurultu": gurultu, "karanlik_oran": (gri <= 5).mean(), "parlak_oran": (gri >= 250).mean()}


t0 = time.time()
# Bütün görüntüleri ölç, tabloyu kaydet
kal = pd.concat([df[["dosya", "sinif", "bolum", "zemin"]],
                 pd.DataFrame([kalite(DATA_DIR / d) for d in df["dosya"]])], axis=1)
kal.round(4).to_csv(OUT_DIR / "kalite_olcumleri.csv", index=False, encoding="utf-8")
print(f"Kalite ölçümleri: {time.time() - t0:.0f} sn")

# Özet: biçim, çözünürlük, kanal, kamera bilgisi, çok karanlık ve çok parlak görüntüler
bilgi = pd.DataFrame({
    "özellik": ["Biçim", "Çözünürlük", "Kanal", "EXIF (kamera bilgisi) olan görüntü",
                "Piksellerinin %5'inden fazlası çok karanlık", "Piksellerinin %5'inden fazlası çok parlak"],
    "değer": [", ".join(f"{k}: {v}" for k, v in kal["bicim"].value_counts().items()),
              ", ".join(f"{w}×{h}: {n}" for (w, h), n in kal.groupby(["genislik", "yukseklik"]).size().items()),
              ", ".join(f"{k} kanal: {v}" for k, v in kal["kanal"].value_counts().items()),
              int((kal["exif"] > 0).sum()), int((kal["karanlik_oran"] > 0.05).sum()), int((kal["parlak_oran"] > 0.05).sum())],
})
goster(bilgi)

# %% [markdown]
# ## 4) Kalite grafikleri
# Dağılımlar ve her ölçünün uç örnekleri. Uç örneklere gözle bakmak önemli: sayının neyi yakaladığını gösterir. Örneğin en düşük keskinlik her zaman bulanıklık demek değildir.

# %%
# Dört ölçünün dağılımı
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
olcu = [("parlaklik", "Ortalama parlaklık (0-255)", "Parlaklık dağılımı", False),
        ("kontrast", "Gri seviye standart sapması", "Kontrast dağılımı", False),
        ("keskinlik", "Laplacian varyansı (log ölçek)", "Keskinlik dağılımı", True),
        ("gurultu", "Tahmini gürültü σ", "Gürültü dağılımı", False)]
for ax, (sutun, xetiket, baslik, logx) in zip(axes.ravel(), olcu):
    # Keskinlik çok geniş bir aralıkta, o yüzden log ölçekte çizilir
    deger = np.log10(kal[sutun]) if logx else kal[sutun]
    ax.hist(deger, bins=60, color="#2f7d4f", alpha=0.85)
    ax.set_title(baslik)
    ax.set_xlabel(xetiket)
    ax.set_ylabel("Görüntü sayısı")
    if logx:
        ax.set_xticks(ax.get_xticks())
        ax.set_xticklabels([f"{10 ** t:,.0f}".replace(",", ".") for t in ax.get_xticks()], fontsize=8)
fig.suptitle("RealWaste: 4.752 görüntünün kalite ölçümleri", fontsize=12, fontweight="bold")
fig.tight_layout()
kaydet(fig, "02_kalite_histogramlari.png")

# Sınıflara göre ortanca değerler
sinif_ozet = (kal.groupby("sinif")[["parlaklik", "kontrast", "keskinlik", "gurultu"]].median().round(1)
              .rename(index=TR).rename(columns={"parlaklik": "parlaklık (ortanca)", "kontrast": "kontrast",
                                                "keskinlik": "keskinlik", "gurultu": "gürültü σ"}))
goster(sinif_ozet)


# Bir ölçünün en düşük ya da en yüksek örneklerini yan yana gösterir
def uc_ornek_paftasi(satirlar, ad, baslik, n=6):
    fig, axes = plt.subplots(len(satirlar), n, figsize=(n * 1.9, len(satirlar) * 2.15))
    for r, (etiket, sutun, artan) in enumerate(satirlar):
        # Ölçüye göre sırala, baştaki n görüntüyü al
        sira = kal.sort_values(sutun, ascending=artan).index[:n]
        for k, i in enumerate(sira):
            ax = axes[r][k]
            ax.imshow(rgb(cv2.resize(oku(DATA_DIR / kal.at[i, "dosya"]), (180, 180), interpolation=cv2.INTER_AREA)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{TR[kal.at[i, 'sinif']]}\n{kal.at[i, sutun]:,.1f}", fontsize=7.5)
            if k == 0:
                ax.set_ylabel(etiket, fontsize=9)
    fig.suptitle(baslik, fontsize=11, fontweight="bold")
    fig.tight_layout()
    kaydet(fig, ad)


# Uç örneklere gözle bak: düşük keskinlik gerçekten bulanıklık mı?
uc_ornek_paftasi([("En düşük\nkeskinlik", "keskinlik", True), ("En karanlık", "parlaklik", True),
                  ("En parlak", "parlaklik", False), ("En gürültülü", "gurultu", False)],
                 "02_kalite_uc_ornekler.png", "Kalite ölçülerinin uç örnekleri (altındaki sayı ölçünün değeri)")

# %% [markdown]
# ## 5) Ön işleme adımları: örnekler
# Üç örnek görüntüde olası ön işleme adımları gösterilir:
# - **Yeniden boyutlandırma:** 524×524 → 224×224. Derin modeller (MobileNetV2) bu boyutu bekler. HOG için 128×128 kullanılır.
# - **Renk uzayı:** RGB'den griye ve HSV'ye dönüşüm. HSV'de renk tonu (H) parlaklıktan (V) ayrıdır, bu yüzden renk histogramı için daha uygundur.
# - **Histogram eşitleme:** global eşitleme ve CLAHE (yerel, sınırlı eşitleme). CLAHE yalnız LAB uzayının parlaklık kanalına uygulanır, renkler bozulmaz.
# - **Filtreleme:** median (tuz-biber gürültüsüne karşı) ve Gauss (genel yumuşatma).
#
# Bu adımların gerçekten işe yarayıp yaramadığına aşağıdaki Deney 2'de doğrulama setiyle karar verilir.

# %%
# CLAHE: eşitlemeyi 8×8 bölgede ayrı yapar, kontrast artışını sınırlar
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# Yalnız parlaklık kanalını (LAB'ın L'si) eşitler, renkler bozulmaz
def clahe_uygula(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# Bütün görüntünün parlaklığını birden eşitler
def global_esitle(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


# Üç örnek görüntü ve gösterilecek adımlar
ORNEKLER = ["Glass/Glass_55.jpg", "Paper/Paper_4.jpg", "Vegetation/Vegetation_110.jpg"]
sutunlar = ["Orijinal 524×524", "224×224", "Gri", "HSV: H (ton)", "HSV: S (doygunluk)", "HSV: V (parlaklık)",
            "Global eşitleme", "CLAHE", "Median 5×5", "Gauss σ=1,5"]
fig, axes = plt.subplots(len(ORNEKLER), len(sutunlar), figsize=(len(sutunlar) * 1.75, len(ORNEKLER) * 1.95))
for r, dosya in enumerate(ORNEKLER):
    bgr = oku(DATA_DIR / dosya)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Her adımı aynı görüntüye uygula
    goruntuler = [rgb(bgr), rgb(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)),
                  cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), hsv[..., 0], hsv[..., 1], hsv[..., 2],
                  rgb(global_esitle(bgr)), rgb(clahe_uygula(bgr)), rgb(cv2.medianBlur(bgr, 5)),
                  rgb(cv2.GaussianBlur(bgr, (0, 0), 1.5))]
    # Sonuçları soldan sağa çiz
    for k, (ax, g) in enumerate(zip(axes[r], goruntuler)):
        ax.imshow(g, cmap="hsv" if k == 3 else "gray" if g.ndim == 2 else None)
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title(sutunlar[k], fontsize=7.5)
        if k == 0:
            ax.set_ylabel(dosya.split("/")[1].replace(".jpg", ""), fontsize=8)
fig.suptitle("Ön işleme adımları: üç örnek", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "02_on_isleme_ornekleri.png")

# Histogram eşitlemenin gri seviye dağılımına etkisi (koyu bir örnek üzerinde)
bgr = oku(DATA_DIR / ORNEKLER[2])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, (ad, g) in zip(axes, [("Orijinal", bgr), ("Global eşitleme", global_esitle(bgr)), ("CLAHE", clahe_uygula(bgr))]):
    gri = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    ax.hist(gri.ravel(), bins=64, range=(0, 255), color="#5b86b8")
    ax.set_title(f"{ad} (ort. {gri.mean():.0f}, std {gri.std():.0f})")
    ax.set_xlabel("Gri seviye")
    ax.set_ylabel("Piksel sayısı")
fig.tight_layout()
kaydet(fig, "02_histogram_esitleme.png")

# Normalizasyon: MobileNetV2 girişleri [-1, 1] aralığını bekler
ornek = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
normal = ornek / 127.5 - 1.0
print(f"Normalizasyon örneği: önce [{ornek.min():.0f}, {ornek.max():.0f}], sonra [{normal.min():.2f}, {normal.max():.2f}]")
print("Not: derin modelde bu işlem modelin içine katman olarak konacak, böylece mobil uygulama ham 0-255 piksel verebilecek.")

# %% [markdown]
# # Bölüm B · Klasik temel yöntem: HOG + renk histogramı + SVM (Soru 2)
# ## 6) Öznitelik çıkarımı
# Her görüntüden iki tür öznitelik çıkarılır:
# - **HOG (Histogram of Oriented Gradients):** Görüntü 128×128 griye indirilir ve 16×16 piksellik hücrelere bölünür. Her hücrede kenar yönlerinin (gradyan açılarının) 9 kutulu histogramı çıkarılır. 2×2 hücrelik bloklar halinde normalize edilir. Toplam 1.764 sayı: nesnenin şekli ve dokusu.
#   - HOG'u numpy ile kendimiz hesaplıyoruz (Dalal ve Triggs, 2005 tarifine göre).
#   - Neden? Hazır `cv2.HOGDescriptor`, Colab'daki OpenCV sürümünde bulunmuyor. Kendi kodumuz her ortamda aynı sonucu verir. Adımlar da kodda açıkça görünüyor: gradyan → hücre histogramı → blok normalizasyonu.
# - **HSV renk histogramı:** H için 32, S için 16, V için 16 kutu, toplam 64 sayı: renk bilgisi. Cam ile plastiği, karton ile kağıdı ayırmada yardımcı olabilir.
#
# Öznitelikler üç ön işleme seçeneği için hesaplanıp önbelleğe yazılır: işlemsiz, CLAHE ve median filtre.

# %%
# Seçilen ön işlemeyi uygular; "yok" ise görüntü olduğu gibi kalır
def on_isle(bgr, yontem):
    if yontem == "clahe":
        return clahe_uygula(bgr)
    if yontem == "median":
        return cv2.medianBlur(bgr, 5)
    return bgr


def hog_hucreleri(gri, hucre=HOG_HUCRE, n_yon=HOG_YON):
    """1-2. adım: gradyan ve hücre başına yön histogramı. Çıktı: (satır hücre, sütun hücre, yön)."""
    # Yatay (gx) ve dikey (gy) parlaklık farkı: fark büyükse orada kenar var
    g = gri.astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]                    # [-1, 0, 1] türev filtresi
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    # Kenarın gücü ve yönü
    buyukluk = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180            # işaretsiz yön: 0-180 derece
    konum = aci / (180 / n_yon) - 0.5                     # her piksel en yakın iki yön kutusuna paylaştırılır
    alt = np.floor(konum).astype(np.int64)
    oran = (konum - alt).astype(np.float32)
    # Her pikselin hangi hücrede olduğunu bul
    H, W = g.shape
    ch, cw = H // hucre, W // hucre
    hucre_no = ((np.arange(H) // hucre)[:, None] * cw + (np.arange(W) // hucre)[None, :])
    # Her hücrede kenar yönlerini say; güçlü kenar daha çok sayılır
    hist = (np.bincount((hucre_no * n_yon + alt % n_yon).ravel(), (buyukluk * (1 - oran)).ravel(), ch * cw * n_yon)
            + np.bincount((hucre_no * n_yon + (alt + 1) % n_yon).ravel(), (buyukluk * oran).ravel(), ch * cw * n_yon))
    return hist.reshape(ch, cw, n_yon).astype(np.float32)


def hog_oznitelik(gri, blok=HOG_BLOK):
    """3. adım: 2×2 hücrelik bloklar (1 hücre kaydırarak), her blok L2-Hys ile normalize edilir."""
    # 2×2 hücrelik blokları birer hücre kaydırarak al
    hist = hog_hucreleri(gri)
    pencere = np.lib.stride_tricks.sliding_window_view(hist, (blok, blok, hist.shape[2]))
    v = pencere.reshape(-1, blok * blok * hist.shape[2])
    # Her bloğu kendi uzunluğuna böl: ışık değişse de sonuç az değişir
    v = v / np.sqrt((v ** 2).sum(1, keepdims=True) + 1e-6)
    v = np.minimum(v, 0.2)                                # Hys: büyük değerleri kırp (ışık değişimlerine dayanıklılık)
    v = v / np.sqrt((v ** 2).sum(1, keepdims=True) + 1e-6)
    # Hepsi tek satır: 7×7 blok × 4 hücre × 9 yön = 1.764 sayı
    return v.ravel()


# Bir görüntüden HOG (1.764 sayı) ve renk histogramı (64 sayı) çıkarır
def oznitelik(bgr, yontem="yok"):
    kucuk = cv2.resize(on_isle(bgr, yontem), (HOG_BOYUT, HOG_BOYUT), interpolation=cv2.INTER_AREA)
    hog = hog_oznitelik(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY))
    # Renk: her kanalda hangi değerden kaç piksel var, say ve orana çevir
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)
    renk = []
    for kanal, kutu in enumerate(HSV_KUTU):
        h = cv2.calcHist([hsv], [kanal], None, [kutu], [0, 180 if kanal == 0 else 256]).ravel()
        renk.append(h / h.sum())
    return hog.astype(np.float32), np.concatenate(renk).astype(np.float32)


# Öznitelikler üç ön işleme seçeneği için ayrı hesaplanır
HOG_X, RENK_X, SURE_MS = {}, {}, {}
for yontem in ON_ISLEME_SECENEKLERI:
    yol = OZ_DIR / f"oznitelik_{yontem}.npz"
    # Daha önce hesaplandıysa diskten oku
    if yol.exists():
        kayit = np.load(yol, allow_pickle=False)
        if ("surum" in kayit.files and str(kayit["surum"]) == OZNITELIK_SURUMU
                and list(kayit["dosya"]) == list(df["dosya"])):
            HOG_X[yontem], RENK_X[yontem], SURE_MS[yontem] = kayit["hog"], kayit["renk"], float(kayit["sure_ms"])
            print(f"{yontem}: önbellekten okundu")
            continue
    # Yoksa bütün görüntülerin özniteliklerini çıkar ve süreyi ölç
    t0 = time.time()
    hog_l, renk_l = [], []
    for d in df["dosya"]:
        h, r = oznitelik(oku(DATA_DIR / d), yontem)
        hog_l.append(h)
        renk_l.append(r)
    HOG_X[yontem], RENK_X[yontem] = np.stack(hog_l), np.stack(renk_l)
    SURE_MS[yontem] = 1000 * (time.time() - t0) / len(df)
    # Sonraki çalıştırma için diske yaz
    np.savez_compressed(yol, hog=HOG_X[yontem], renk=RENK_X[yontem], dosya=np.array(df["dosya"].tolist(), dtype=str),
                        sure_ms=SURE_MS[yontem], surum=np.array(OZNITELIK_SURUMU))
    print(f"{yontem}: {HOG_X[yontem].shape[1]} HOG + {RENK_X[yontem].shape[1]} renk özniteliği, "
          f"görüntü başına {SURE_MS[yontem]:.1f} ms (okuma dahil)")

# HOG neye bakıyor? Modelin kullandığı hücre histogramları çizilir: her hücrede baskın kenar yönleri çizgiyle.
def hog_cizimi(ax, gri, hucre=HOG_HUCRE, n_yon=HOG_YON):
    hist = hog_hucreleri(gri)
    # En güçlü kenar 1 olacak şekilde ölçekle
    hist = hist / (hist.max() + 1e-9)
    ax.set_facecolor("black")
    for i in range(hist.shape[0]):
        for j in range(hist.shape[1]):
            for k, v in enumerate(hist[i, j]):
                if v < 0.12:  # zemindeki zayıf kenarları çizme, nesnenin hatları öne çıksın
                    continue
                teta = np.deg2rad((k + 0.5) * 180 / n_yon + 90)  # çizgi kenar yönünde (gradyana dik)
                dx, dy = np.cos(teta) * hucre / 2 * 0.9, np.sin(teta) * hucre / 2 * 0.9
                # Hücrenin ortasından geçen çizgi; parlak görünen yön o hücrede baskın
                cx, cy = j * hucre + hucre / 2, i * hucre + hucre / 2
                ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="white", lw=1.4, alpha=float(min(1.0, 2.0 * v)))
    ax.set_xlim(0, gri.shape[1])
    ax.set_ylim(gri.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])


# Dört örnekte: üstte görüntü, altta HOG'un gördüğü kenarlar
HOG_ORNEKLERI = ["Metal/Metal_1.jpg", "Plastic/Plastic_1.jpg", "Glass/Glass_1.jpg", "Cardboard/Cardboard_7.jpg"]
fig, axes = plt.subplots(2, len(HOG_ORNEKLERI), figsize=(len(HOG_ORNEKLERI) * 2.6, 5.4))
for k, dosya in enumerate(HOG_ORNEKLERI):
    kucuk = cv2.resize(oku(DATA_DIR / dosya), (HOG_BOYUT, HOG_BOYUT), interpolation=cv2.INTER_AREA)
    axes[0][k].imshow(rgb(kucuk))
    axes[0][k].set_title(f"{TR[dosya.split('/')[0]]}: 128×128", fontsize=9)
    axes[0][k].set_xticks([])
    axes[0][k].set_yticks([])
    # Alt sıra: aynı görüntünün HOG çizimi
    hog_cizimi(axes[1][k], cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY))
    axes[1][k].set_title("HOG: hücrelerdeki kenar yönleri", fontsize=8)
fig.suptitle("HOG özniteliği neye bakıyor?", fontsize=11, fontweight="bold")
fig.tight_layout()
kaydet(fig, "02_hog_gorsellestirme.png")

# %% [markdown]
# ## 7) Deney 1: hangi öznitelikler? (doğrulama seti)
# SVM (RBF çekirdek, `C=10`) eğitim setinde eğitilir ve doğrulama setinde ölçülür. Üç öznitelik seti karşılaştırılır: yalnız HOG, yalnız renk, HOG + renk.
# - Öznitelikler önce standartlaştırılır: ortalama 0, standart sapma 1.
# - HOG'da 1.764, renkte 64 sayı var. Birleştirince HOG'un sayıca baskın olmaması için her blok kendi boyutunun kareköküne bölünür. Böylece iki blok uzaklık hesabına eşit ağırlıkla girer.
# - Sınıflar dengesiz olduğu için `class_weight="balanced"` kullanılır.
# - Ana ölçüt macro F1.

# %%
# scikit-learn: başarı ölçüleri, ölçekleme ve SVM
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def matris(oznitelikler, yontem):
    """Seçilen blokları standartlaştırıp boyutlarına göre ağırlıklandırarak birleştirir (ölçekleyici eğitim setinden öğrenir)."""
    bloklar = []
    for ad in oznitelikler:
        X = HOG_X[yontem] if ad == "HOG" else RENK_X[yontem]
        # Ölçekleme yalnız eğitim setinden öğrenilir; doğrulama ve testten bilgi sızmaz
        olcek = StandardScaler().fit(X[EGITIM])
        # Boyutun kareköküne böl: 1.764 sayılık HOG, 64 sayılık rengi ezmesin
        bloklar.append(olcek.transform(X) / np.sqrt(X.shape[1]))
    return np.hstack(bloklar).astype(np.float32)


# SVM'i eğitim setinde eğitir, doğrulama setinde ölçer
def svm_dene(X, C):
    t0 = time.time()
    # C: hataya verilen ceza, rbf: eğri sınır, balanced: az örnekli sınıfın hatası daha pahalı
    model = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced").fit(X[EGITIM], y[EGITIM])
    tahmin_v = model.predict(X[DOGRULAMA])
    return {"egitim_dogruluk": accuracy_score(y[EGITIM], model.predict(X[EGITIM])),
            "dogrulama_dogruluk": accuracy_score(y[DOGRULAMA], tahmin_v),
            "dogrulama_macro_f1": f1_score(y[DOGRULAMA], tahmin_v, average="macro"),
            "sure_sn": time.time() - t0}


# Hangi öznitelik daha iyi: yalnız kenar, yalnız renk, ikisi birlikte?
deney1 = {}
for ad, bloklar in [("Yalnız HOG", ["HOG"]), ("Yalnız renk (HSV)", ["Renk"]), ("HOG + renk", ["HOG", "Renk"])]:
    deney1[ad] = svm_dene(matris(bloklar, "yok"), C_VARSAYILAN)
    print(f"{ad:18s} doğrulama macro F1 {deney1[ad]['dogrulama_macro_f1']:.3f} | "
          f"doğruluk {deney1[ad]['dogrulama_dogruluk']:.3f} | eğitim doğruluğu {deney1[ad]['egitim_dogruluk']:.3f}")


# Deney sonuçlarını çubuk grafikle gösterir (macro F1 ve doğruluk)
def cubuk_grafigi(sonuclar, baslik, ad):
    isimler = list(sonuclar)
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(isimler) + 1.3))
    f1 = [sonuclar[k]["dogrulama_macro_f1"] for k in isimler]
    dog = [sonuclar[k]["dogrulama_dogruluk"] for k in isimler]
    yer = np.arange(len(isimler))
    ax.barh(yer - 0.2, f1, height=0.38, color="#2f7d4f", label="macro F1")
    ax.barh(yer + 0.2, dog, height=0.38, color="#9cc9ad", label="doğruluk")
    # Çubukların ucuna değerleri yaz
    for k in range(len(isimler)):
        ax.text(f1[k] + 0.005, yer[k] - 0.2, f"{f1[k]:.3f}", va="center", fontsize=8)
        ax.text(dog[k] + 0.005, yer[k] + 0.2, f"{dog[k]:.3f}", va="center", fontsize=8)
    ax.set_yticks(yer)
    ax.set_yticklabels(isimler)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Doğrulama seti")
    ax.set_title(baslik)
    ax.legend(loc="lower right", fontsize=8)
    kaydet(fig, ad)


cubuk_grafigi(deney1, "Deney 1: öznitelik seti (SVM, C=10)", "02_deney1_oznitelik.png")

# %% [markdown]
# ## 8) Deney 2: ön işleme işe yarıyor mu? (doğrulama seti)
# En iyi öznitelik setiyle üç ön işleme seçeneği karşılaştırılır: işlemsiz, CLAHE ve median filtre. Fark 0,005 macro F1'den küçükse daha basit olan seçenek (işlemsiz) tercih edilir.

# %%
# Deney 1'in birincisiyle devam et
en_iyi_oz = max(deney1, key=lambda k: deney1[k]["dogrulama_macro_f1"])
BLOKLAR = {"Yalnız HOG": ["HOG"], "Yalnız renk (HSV)": ["Renk"], "HOG + renk": ["HOG", "Renk"]}[en_iyi_oz]
# Üç ön işleme seçeneğini aynı SVM ile dene
deney2 = {}
for yontem in ON_ISLEME_SECENEKLERI:
    deney2[yontem] = svm_dene(matris(BLOKLAR, yontem), C_VARSAYILAN)
    print(f"{yontem:7s} doğrulama macro F1 {deney2[yontem]['dogrulama_macro_f1']:.3f} | "
          f"doğruluk {deney2[yontem]['dogrulama_dogruluk']:.3f}")
cubuk_grafigi({{"yok": "İşlemsiz", "clahe": "CLAHE", "median": "Median 5×5"}[k]: v for k, v in deney2.items()},
              f"Deney 2: ön işleme ({en_iyi_oz}, SVM, C=10)", "02_deney2_on_isleme.png")

# Kazanç 0,005'ten küçükse basit olanı seç: işlemsiz
en_iyi_on = max(deney2, key=lambda k: deney2[k]["dogrulama_macro_f1"])
if en_iyi_on != "yok" and deney2[en_iyi_on]["dogrulama_macro_f1"] - deney2["yok"]["dogrulama_macro_f1"] < 0.005:
    en_iyi_on = "yok"
print(f"Seçilen ön işleme: {en_iyi_on}")

# %% [markdown]
# ## 9) Deney 3: C değeri ve aşırı öğrenme (doğrulama seti)
# SVM'de `C` büyüdükçe model eğitim verisine daha sıkı uyar. Eğitim doğruluğu artarken doğrulama başarısı bir noktadan sonra artmıyorsa, model ezberlemeye (aşırı öğrenmeye) başlamıştır.
#
# `C`, doğrulama macro F1'e göre seçilir. En iyiye 0,005'ten yakın olan değerler arasından en küçük `C` alınır, yani daha basit ve daha az ezberleyen model.

# %%
# Farklı C değerlerini dene
X_secili = matris(BLOKLAR, en_iyi_on)
deney3 = {C: svm_dene(X_secili, C) for C in C_DEGERLERI}
for C, s in deney3.items():
    print(f"C={C:<5} eğitim doğruluğu {s['egitim_dogruluk']:.3f} | doğrulama doğruluğu {s['dogrulama_dogruluk']:.3f} | "
          f"doğrulama macro F1 {s['dogrulama_macro_f1']:.3f}")
# En iyiye 0,005'ten yakın olanların en küçüğünü al: daha basit model, daha az ezber
en_iyi_f1 = max(s["dogrulama_macro_f1"] for s in deney3.values())
EN_IYI_C = min(C for C in C_DEGERLERI if deney3[C]["dogrulama_macro_f1"] >= en_iyi_f1 - 0.005)
print(f"Seçilen C: {EN_IYI_C} (en iyi doğrulama macro F1 {en_iyi_f1:.3f}, seçilenin {deney3[EN_IYI_C]['dogrulama_macro_f1']:.3f})")

# Eğitim ile doğrulama çizgisi arasındaki açıklık ezberi gösterir
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(C_DEGERLERI, [deney3[C]["egitim_dogruluk"] for C in C_DEGERLERI], "o-", label="eğitim doğruluğu")
ax.plot(C_DEGERLERI, [deney3[C]["dogrulama_dogruluk"] for C in C_DEGERLERI], "o-", label="doğrulama doğruluğu")
ax.plot(C_DEGERLERI, [deney3[C]["dogrulama_macro_f1"] for C in C_DEGERLERI], "o--", label="doğrulama macro F1")
# Noktalı çizgi: seçilen C
ax.axvline(EN_IYI_C, color="gray", ls=":", lw=1)
ax.set_xscale("log")
ax.set_xticks(C_DEGERLERI)
ax.set_xticklabels([str(C) for C in C_DEGERLERI])
ax.set_ylim(0, 1.02)
ax.set_xlabel("SVM C değeri (log ölçek)")
ax.set_ylabel("Başarı")
ax.set_title("Deney 3: C büyüdükçe eğitim ile doğrulama arası açılıyor")
ax.legend(fontsize=8, loc="lower right")
kaydet(fig, "02_deney3_C_secimi.png")

# %% [markdown]
# ## 10) Test seti: bir kez ölçüm
# Seçilen ayarlarla (öznitelik seti, ön işleme, `C`) model eğitim setinde eğitilir ve **test setinde bir kez** ölçülür.
#
# Ölçülenler:
# - genel doğruluk ve macro F1
# - sınıf başına kesinlik, duyarlılık ve F1
# - karışıklık matrisi
# - iki zemin türünde ayrı ayrı doğruluk
# - süre: öznitelik çıkarımı ve tahmin
#
# **Zemin karşılaştırmasında dikkat:** İki zemin grubunda sınıf karışımı farklı. Örneğin camın çoğu soğuk zeminde, bitkinin neredeyse hepsi gri zeminde. Bu yüzden iki grup arasındaki doğruluk farkı yalnızca zeminden kaynaklanmayabilir. Renk histogramı bütün görüntüden çıkarıldığı için zemin rengini de içeriyor. Derin modelde Grad-CAM ile buna ayrıca bakılacak.

# %%
# Seçilen ayarlarla son modeli eğit
model = SVC(C=EN_IYI_C, kernel="rbf", gamma="scale", class_weight="balanced").fit(X_secili[EGITIM], y[EGITIM])
t0 = time.time()
# Test seti bu defterde yalnız burada ölçülür
tahmin = model.predict(X_secili[TEST])
tahmin_ms = 1000 * (time.time() - t0) / TEST.sum()
gercek = y[TEST]
# Genel başarı: doğruluk ve macro F1
test_dogruluk = accuracy_score(gercek, tahmin)
test_f1 = f1_score(gercek, tahmin, average="macro")
print(f"TEST: doğruluk {test_dogruluk:.3f} | macro F1 {test_f1:.3f} | {TEST.sum()} görüntü")

# Sınıf başına kesinlik, duyarlılık ve F1
k, d, f, n = precision_recall_fscore_support(gercek, tahmin, labels=range(len(SINIFLAR)), zero_division=0)
sinif_rapor = pd.DataFrame({"kesinlik": k, "duyarlılık": d, "F1": f, "test görüntüsü": n},
                           index=[TR[c] for c in SINIFLAR]).round(3)
goster(sinif_rapor)
sinif_rapor.to_csv(OUT_DIR / "klasik_sinif_raporu.csv", encoding="utf-8")

# Karışıklık matrisi: satır gerçek sınıf, sütun tahmin
cm = confusion_matrix(gercek, tahmin, labels=range(len(SINIFLAR)), normalize="true")
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
# Hücrelere oranları yaz (çok küçükleri boş bırak)
for i in range(len(SINIFLAR)):
    for j in range(len(SINIFLAR)):
        if cm[i, j] >= 0.005:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if cm[i, j] > 0.5 else "black")
# Eksenlerde Türkçe sınıf adları
etiketler = [TR[c] for c in SINIFLAR]
ax.set_xticks(range(len(SINIFLAR)))
ax.set_xticklabels(etiketler, rotation=45, ha="right")
ax.set_yticks(range(len(SINIFLAR)))
ax.set_yticklabels(etiketler)
ax.set_xlabel("Tahmin edilen sınıf")
ax.set_ylabel("Gerçek sınıf")
ax.set_title(f"Klasik yöntem, test seti (satıra göre normalize)\ndoğruluk {test_dogruluk:.3f}, macro F1 {test_f1:.3f}")
fig.colorbar(im, ax=ax, fraction=0.046)
kaydet(fig, "02_klasik_karisiklik_matrisi.png")

# Gri ve soğuk zeminde ayrı ayrı doğruluk
zemin_test = df.loc[TEST, "zemin"].to_numpy()
zemin_sonuc = {z: float(accuracy_score(gercek[zemin_test == z], tahmin[zemin_test == z])) for z in ("gri", "soguk")}
print("Zemin türüne göre test doğruluğu:", {z: round(v, 3) for z, v in zemin_sonuc.items()},
      "| test görüntüsü:", {z: int((zemin_test == z).sum()) for z in ("gri", "soguk")})
print(f"Süre: öznitelik çıkarımı {SURE_MS[en_iyi_on]:.1f} ms/görüntü (okuma dahil), SVM tahmini {tahmin_ms:.2f} ms/görüntü")

# Sonuçları 03 ve 04 defterlerinin okuyacağı dosyaya yaz
sonuc = {
    "model": "Klasik: " + en_iyi_oz + " + SVM (RBF)",
    "tarih": time.strftime("%Y-%m-%d %H:%M"),
    "ortam": "colab" if IN_COLAB else "yerel",
    "surumler": {"python": sys.version.split()[0], "opencv": cv2.__version__, "numpy": np.__version__,
                 "sklearn": __import__("sklearn").__version__},
    # Seçilen ayarlar
    "ayarlar": {"oznitelik": en_iyi_oz, "on_isleme": en_iyi_on, "C": EN_IYI_C, "gamma": "scale",
                "class_weight": "balanced",
                "hog": {"boyut": HOG_BOYUT, "hucre": HOG_HUCRE, "blok_hucre": HOG_BLOK, "yon": HOG_YON,
                        "normalizasyon": "L2-Hys", "uygulama": "numpy (kendi kodumuz)", "surum": OZNITELIK_SURUMU},
                "hsv_kutu": list(HSV_KUTU)},
    "deney1_oznitelik": deney1, "deney2_on_isleme": deney2, "deney3_C": {str(C): v for C, v in deney3.items()},
    # Test sonuçları
    "test": {"dogruluk": test_dogruluk, "macro_f1": test_f1, "goruntu": int(TEST.sum()),
             "sinif": sinif_rapor.to_dict(orient="index"), "zemin_dogruluk": zemin_sonuc},
    "sure_ms": {"oznitelik_cikarimi": SURE_MS[en_iyi_on], "svm_tahmini": tahmin_ms},
}
# Dosyaya yaz
(OUT_DIR / "sonuclar_klasik.json").write_text(
    json.dumps(sonuc, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
    encoding="utf-8")
print("Kaydedildi:", OUT_DIR / "sonuclar_klasik.json")

# %% [markdown]
# ## 11) Örnek tahminler
# Test setinden rastgele 8 doğru ve 8 yanlış tahmin. Başlıkta gerçek sınıf ve modelin tahmini var. Yanlışlar hata analizi için ipucu verir: hangi sınıflar karışıyor, hangi görüntü koşullarında?

# %%
# Testten rastgele 8 doğru ve 8 yanlış tahmin seç
test_idx = np.nonzero(TEST)[0]
rng = np.random.default_rng(SEED)
dogrular = rng.choice(test_idx[tahmin == gercek], size=min(8, int((tahmin == gercek).sum())), replace=False)
yanlislar = rng.choice(test_idx[tahmin != gercek], size=min(8, int((tahmin != gercek).sum())), replace=False)
tahmin_sozluk = dict(zip(test_idx, tahmin))
# Üst sıra doğrular (yeşil çerçeve), alt sıra yanlışlar (kırmızı çerçeve)
fig, axes = plt.subplots(2, 8, figsize=(16, 5.6), gridspec_kw={"hspace": 0.45})
for r, (secim, renk_, baslik) in enumerate([(dogrular, "#2f7d4f", "doğru"), (yanlislar, "#b3261e", "yanlış")]):
    for k in range(8):
        ax = axes[r][k]
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= len(secim):
            ax.axis("off")
            continue
        # Görüntüyü, gerçek sınıfını ve tahmini göster
        i = secim[k]
        ax.imshow(rgb(cv2.resize(oku(DATA_DIR / df.at[i, "dosya"]), (180, 180), interpolation=cv2.INTER_AREA)))
        ax.set_title(f"gerçek: {TR[SINIFLAR[y[i]]]}\ntahmin: {TR[SINIFLAR[tahmin_sozluk[i]]]}", fontsize=7.5, color=renk_)
        for kenar in ax.spines.values():
            kenar.set_edgecolor(renk_)
            kenar.set_linewidth(2)
fig.suptitle("Klasik yöntem: test setinden doğru (üst) ve yanlış (alt) tahminler", fontsize=11, fontweight="bold")
fig.subplots_adjust(top=0.84, bottom=0.02, left=0.01, right=0.99, hspace=0.45, wspace=0.08)
kaydet(fig, "02_klasik_ornek_tahminler.png")
