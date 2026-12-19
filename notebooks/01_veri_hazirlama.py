# %% [markdown]
# # 01 · Veri hazırlama: RealWaste'i grupla ve böl
#
# Bu defter RealWaste veri setini indirir ve kontrol eder. Sonra aynı nesnenin fotoğraflarını gruplar ve veriyi **%70 eğitim / %15 doğrulama / %15 test** olarak böler. Aynı gruptaki fotoğraflar hep aynı sete düşer. Böylece eğitimde görülen bir nesne test setine sızmaz.
#
# **Neden gerekli?** Veri setinde aynı nesnenin farklı açılardan çekilmiş birden çok fotoğrafı var (ör. Metal_3 ve Metal_5 aynı boya kutusu). Rastgele bölünürse aynı nesne hem eğitimde hem testte olur ve sonuç olduğundan iyi görünür.
#
# **Nasıl?** Önceden eğitilmiş MobileNetV2 (ImageNet) her fotoğraftan 1280 sayılık bir öznitelik vektörü çıkarır. Vektörleri birbirine çok benzeyen fotoğraflar aynı gruba konur. Bölme kısa bir fonksiyonla yapılır: sınıf oranları korunur, gruplar bölünmez, sonuç her ortamda (yerel, Colab) aynı çıkar.
#
# **Çıktılar** (`ciktilar/` klasörü):
# - `splits.csv`: her görüntünün sınıfı, dosya numarası, grubu, bölümü (train/val/test) ve zemin tonu
# - `gruplama_ozet.json`: kullanılan eşikler ve sayılar
# - `sekiller/`: sunumda kullanılabilecek grafikler
#
# **Colab'da çalıştırma:** Dosya → Not defteri yükle ile bu dosyayı açın, sonra Çalışma zamanı → Tümünü çalıştır. GPU gerekmez. İlk çalıştırma yaklaşık 10 dakika sürer (veri indirme ve öznitelik çıkarımı). Çıktılar Google Drive'da `DersProje/ciktilar` klasörüne yazılır.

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

# Grafik çizme ve görüntü okuma
import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")  # betik olarak çalışırken pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
from PIL import Image

# Tohum sabit: rastgele seçimler her çalıştırmada aynı çıkar
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Klasörler
DRIVE_KULLAN = True  # Colab'da çıktılar Google Drive'a yazılsın mı?
if IN_COLAB:
    DATA_ROOT = Path("/content/data")
    MODEL_DIR = Path("/content/models")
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
    MODEL_DIR = ROOT / "models"
    OUT_DIR = ROOT / "ciktilar"

# Veri ve şekil klasörleri; yoksa oluşturulur
DATA_DIR = DATA_ROOT / "realwaste" / "RealWaste"
FIG_DIR = OUT_DIR / "sekiller"
for d in (DATA_ROOT, MODEL_DIR, OUT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Veri setinin resmi adresi
UCI_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
ZIP_BOYUT = 688_545_323  # bayt; indirmenin tam olduğunu kontrol etmek için
# Her sınıfta olması gereken görüntü sayısı
BEKLENEN = {
    "Cardboard": 461, "Food Organics": 411, "Glass": 420, "Metal": 790,
    "Miscellaneous Trash": 495, "Paper": 500, "Plastic": 921,
    "Textile Trash": 318, "Vegetation": 436,
}
# Sınıfların Türkçe adları
TR = {
    "Cardboard": "Karton", "Food Organics": "Yemek atığı", "Glass": "Cam", "Metal": "Metal",
    "Miscellaneous Trash": "Diğer çöp", "Paper": "Kağıt", "Plastic": "Plastik",
    "Textile Trash": "Tekstil", "Vegetation": "Bitki",
}

# Gruplama kuralları (kosinüs benzerliği). Seçimin gerekçesi 7. ve 8. adımlarda.
# Aynı nesnenin fotoğrafları çoğunlukla art arda çekilmiş: numaralar uzaklaştıkça daha yüksek benzerlik istenir.
T_YUKSEK = 0.88   # kural 1: bu benzerlik ve üstü her durumda aynı grup (numaraya bakılmaz)
T_ARDISIK = 0.70  # kural 2: aynı sınıf, numara farkı en fazla K_ARDISIK ve benzerlik bu ve üstü
K_ARDISIK = 3
T_YAKIN = 0.83    # kural 3: aynı sınıf, numara farkı en fazla K_YAKIN ve benzerlik bu ve üstü
K_YAKIN = 50

# Gözle doğrulanmış aynı nesne çiftleri: gruplamanın bunları yakalayıp yakalamadığı 8. adımda kontrol edilir.
DOGRULANMIS_AYNI = [
    ("Plastic/Plastic_688.jpg", "Plastic/Plastic_733.jpg"), ("Cardboard/Cardboard_132.jpg", "Cardboard/Cardboard_158.jpg"),
    ("Metal/Metal_655.jpg", "Metal/Metal_658.jpg"), ("Plastic/Plastic_1.jpg", "Plastic/Plastic_2.jpg"),
    ("Plastic/Plastic_29.jpg", "Plastic/Plastic_30.jpg"), ("Metal/Metal_3.jpg", "Metal/Metal_5.jpg"),
    ("Food Organics/Food Organics_81.jpg", "Food Organics/Food Organics_82.jpg"),
    ("Cardboard/Cardboard_94.jpg", "Cardboard/Cardboard_95.jpg"), ("Paper/Paper_55.jpg", "Paper/Paper_56.jpg"),
    ("Metal/Metal_456.jpg", "Metal/Metal_513.jpg"), ("Cardboard/Cardboard_443.jpg", "Cardboard/Cardboard_444.jpg"),
    ("Plastic/Plastic_72.jpg", "Plastic/Plastic_73.jpg"),
    ("Textile Trash/Textile Trash_304.jpg", "Textile Trash/Textile Trash_305.jpg"),
    ("Metal/Metal_385.jpg", "Metal/Metal_386.jpg"), ("Plastic/Plastic_474.jpg", "Plastic/Plastic_475.jpg"),
]

# Bölme oranları: eğitim, doğrulama, test
ORANLAR = (0.70, 0.15, 0.15)
BOLUMLER = np.array(["train", "val", "test"])

# Grafiklerin ortak görünümü
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})


def kaydet(fig, ad):
    """Şekli sekiller/ klasörüne kaydeder, defterde gösterir."""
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


print(f"Ortam: {'Colab' if IN_COLAB else 'yerel'} | veri: {DATA_DIR} | çıktılar: {OUT_DIR}")

# %% [markdown]
# ## 2) Veriyi indir ve kontrol et
# Veri yoksa UCI'dan indirilir. Zip boyutu ve sınıf başına dosya sayıları beklenen değerlerle karşılaştırılır. Bir şey tutmazsa defter burada durur.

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
                # sunucu boyutu bildirmezse (Content-Length yok) yalnız inen miktarı yaz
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
        for ad in z.namelist():  # zip içinden klasör dışına yazma girişimi var mı?
            assert not ad.startswith(("/", "\\")) and ".." not in Path(ad).parts, f"Güvensiz yol: {ad}"
        z.extractall(DATA_ROOT)
    # Klasöre kısa ad ver, artık gerekmeyen zip'i sil
    (DATA_ROOT / "realwaste-main").rename(DATA_ROOT / "realwaste")
    zip_yolu.unlink()

# Her klasör bir sınıf: klasör adlarını oku, içindeki görüntüleri say
SINIFLAR = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
sayim = {c: len(list((DATA_DIR / c).glob("*.jpg"))) for c in SINIFLAR}
# Sayılar beklenenle aynı değilse defter burada durur
assert sayim == BEKLENEN, f"Sayılar beklenenden farklı: {sayim}"
print(f"Veri tamam: {sum(sayim.values())} görüntü, {len(SINIFLAR)} sınıf")

# %% [markdown]
# ## 3) Dosya tablosu
# Her satır bir görüntü: dosya yolu, sınıf ve dosya adındaki numara. Numara önemli, çünkü aynı nesnenin fotoğrafları çoğunlukla art arda numaralanmış.

# %%
# Her görüntü için bir satır: dosya yolu, sınıf ve dosya adındaki numara
kayit = []
for c in SINIFLAR:
    for p in (DATA_DIR / c).glob("*.jpg"):
        # Dosya adının sonundaki numarayı al (Metal_12.jpg için 12)
        no = int(re.search(r"_(\d+)\.jpg$", p.name).group(1))
        kayit.append({"dosya": f"{c}/{p.name}", "sinif": c, "no": no})
# Tabloyu sınıfa ve numaraya göre sırala
df = pd.DataFrame(kayit).sort_values(["sinif", "no"]).reset_index(drop=True)
# Sınıf adlarını sayıya çevir (0-8); hesaplar sayılarla yapılır
y = df["sinif"].map({c: i for i, c in enumerate(SINIFLAR)}).to_numpy()
print(df.shape)
goster(df.head())

# %% [markdown]
# ## 4) Zemin tonu
# Fotoğrafların bir kısmı mavimsi, bir kısmı gri zeminde çekilmiş. Görüntünün 24 piksellik kenar şeridinin ortanca rengine bakılır. Mavi ile kırmızı kanal arasındaki fark iki kümeye ayrılır: "soğuk" ve "gri". Bu etiket ileride test sonucunu iki zemin türü için ayrı raporlamakta kullanılacak.

# %%
# Görüntünün kenar şeridinin ortanca rengini bulur; kenarda çoğunlukla zemin görünür
def kenar_rengi(yol, b=24):
    with Image.open(yol) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
    # Üst, alt, sol ve sağ şeritteki bütün pikseller
    serit = np.concatenate([
        a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
        a[b:-b, :b].reshape(-1, 3), a[b:-b, -b:].reshape(-1, 3),
    ])
    return np.median(serit, axis=0)


t0 = time.time()
# Bütün görüntülerin kenar rengi ve mavi ile kırmızı arasındaki fark
kenar = np.stack([kenar_rengi(DATA_DIR / d) for d in df["dosya"]])
mavi_fark = kenar[:, 2] - kenar[:, 0]

# Farkları iki kümeye ayır: her değer yakın merkeze gider, merkezler yeniden hesaplanır
merkez = np.percentile(mavi_fark, [20, 80]).astype(float)  # iki kümeli 1B k-ortalama
for _ in range(100):
    kume = (np.abs(mavi_fark - merkez[1]) < np.abs(mavi_fark - merkez[0])).astype(int)
    yeni = np.array([mavi_fark[kume == k].mean() for k in (0, 1)])
    if np.allclose(yeni, merkez):
        break
    merkez = yeni
# Mavi farkı yüksek olan küme "soğuk", öbürü "gri" zemin
df["zemin"] = np.where(kume == 1, "soguk", "gri")
print(f"Küme merkezleri (mavi - kırmızı): {merkez.round(1)} | sınır ≈ {merkez.mean():.1f} | süre {time.time() - t0:.0f} sn")

# Her sınıfta soğuk zeminin yüzdesi
zemin_tablo = (df.groupby("sinif")["zemin"].apply(lambda s: 100 * (s == "soguk").mean())
               .rename("soguk_zemin_yuzde").round(1).sort_values(ascending=False))
goster(zemin_tablo.to_frame())

# Grafik: sınıflara göre soğuk zemin oranı
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh([TR[c] for c in zemin_tablo.index], zemin_tablo.values, color="#5b86b8")
ax.invert_yaxis()
ax.set_xlabel("Soğuk (mavimsi) zemindeki görüntü oranı (%)")
ax.set_title("Zemin tonu sınıfa göre değişiyor")
ax.set_xlim(0, 100)
for i, v in enumerate(zemin_tablo.values):
    ax.text(v + 1, i, f"%{v:.0f}", va="center", fontsize=9)
kaydet(fig, "zemin_tonu_sinif.png")

# %% [markdown]
# ## 5) Öznitelik çıkarımı (MobileNetV2, ImageNet)
# Her görüntü 224×224'e getirilip önceden eğitilmiş MobileNetV2'ye verilir. Sınıflandırma katmanı çıkarıldığı için model 1280 sayılık bir vektör verir. Vektörler birim uzunluğa getirilir, böylece iki vektörün iç çarpımı kosinüs benzerliği olur (1 = aynı yön).
#
# CPU yeterli. Sonuç diske yazılır, defter tekrar çalıştırılınca yeniden hesaplanmaz.

# %%
# PyTorch: yalnız bu defterde, hazır ağdan öznitelik çıkarmak için kullanılıyor
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

# Hazır MobileNetV2'nin ağırlıkları ve önbellek dosyaları
torch.manual_seed(SEED)
AGIRLIK = MobileNet_V2_Weights.IMAGENET1K_V2
EMB_YOLU = OUT_DIR / "embeddings_mobilenetv2.npy"
LISTE_YOLU = OUT_DIR / "embeddings_dosyalar.txt"


# Görüntüleri tek tek okuyup modelin istediği biçime çevirir
class Goruntuler(Dataset):
    def __init__(self, dosyalar, donusum):
        self.dosyalar, self.donusum = dosyalar, donusum

    def __len__(self):
        return len(self.dosyalar)

    def __getitem__(self, i):
        with Image.open(DATA_DIR / self.dosyalar[i]) as im:
            return self.donusum(im.convert("RGB"))


# Öznitelikler aynı dosyalar için daha önce hesaplandıysa diskten okunur
onbellek_gecerli = (EMB_YOLU.exists() and LISTE_YOLU.exists()
                    and LISTE_YOLU.read_text(encoding="utf-8").splitlines() == list(df["dosya"]))
if onbellek_gecerli:
    E = np.load(EMB_YOLU)
    print("Öznitelikler önbellekten okundu:", E.shape)
else:
    # Hazır ağı kur ve ImageNet'te öğrendiği ağırlıkları yükle
    model = mobilenet_v2(weights=None)
    durum = torch.hub.load_state_dict_from_url(AGIRLIK.url, model_dir=str(MODEL_DIR), check_hash=True, progress=False)
    model.load_state_dict(durum)
    model.classifier = torch.nn.Identity()  # 1000 sınıflık çıkış yerine 1280 sayılık öznitelik
    # Tahmin kipi: ağın içindeki değerler sabit kalır
    model.eval()
    # Görüntüler 64'erli gruplar hâlinde verilir
    yukleyici = DataLoader(Goruntuler(list(df["dosya"]), AGIRLIK.transforms()),
                           batch_size=64, shuffle=False, num_workers=2 if IN_COLAB else 0)
    parcalar, t0 = [], time.time()
    # Yalnız tahmin yapılıyor, eğitim yok; bu yüzden daha hızlı
    with torch.inference_mode():
        for k, x in enumerate(yukleyici):
            parcalar.append(model(x).numpy())
            if k % 15 == 0:
                print(f"  {min((k + 1) * 64, len(df))}/{len(df)} görüntü, {time.time() - t0:.0f} sn")
    # Vektörleri birleştir, uzunluklarını 1 yap: çarpımları kosinüs benzerliği olur
    E = np.concatenate(parcalar).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    # Bir daha hesaplamamak için diske yaz
    np.save(EMB_YOLU, E)
    LISTE_YOLU.write_text("\n".join(df["dosya"]), encoding="utf-8")
    print(f"Öznitelikler hazır: {E.shape}, süre {time.time() - t0:.0f} sn")

# %% [markdown]
# ## 6) Benzerlik
# Her görüntünün diğer tüm görüntülerle kosinüs benzerliği hesaplanır. Sonra iki soruya bakılır:
# - Her görüntünün kendi sınıfındaki en benzer görüntüsü ne kadar benzer? Bir de başka sınıftaki en benzeri?
# - Art arda numaralı fotoğraflar, aynı sınıftan rastgele seçilen iki fotoğraftan daha mı benzer?

# %%
# Her görüntünün öbür bütün görüntülerle benzerliği (4.752 × 4.752 tablo)
S = E @ E.T
# Görüntünün kendisiyle benzerliği sayılmasın
np.fill_diagonal(S, -1.0)
# Her görüntünün kendi sınıfındaki ve başka sınıftaki en yakın benzeri
ayni_sinif = y[:, None] == y[None, :]
nn_ayni = np.where(ayni_sinif, S, -1.0).max(1)
nn_farkli = np.where(~ayni_sinif, S, -1.0).max(1)

# Art arda numaralı fotoğraf çiftleri
no = df["no"].to_numpy()
ardisik_i, ardisik_j = [], []
for c in range(len(SINIFLAR)):
    idx = np.nonzero(y == c)[0]  # df sınıf ve numaraya göre sıralı
    ardisik_i += list(idx[:-1])
    ardisik_j += list(idx[1:])
ardisik = S[ardisik_i, ardisik_j]
# Karşılaştırma için aynı sınıftan rastgele çiftler
rng = np.random.default_rng(SEED)
rast_i = rng.integers(0, len(df), 20000)
rast_j = np.array([rng.choice(np.nonzero(y == y[i])[0]) for i in rast_i])
gecerli = rast_i != rast_j
rastgele = S[rast_i[gecerli], rast_j[gecerli]]
print(f"Art arda numaralı çiftler: ortanca benzerlik {np.median(ardisik):.3f}")
print(f"Aynı sınıftan rastgele çiftler: ortanca benzerlik {np.median(rastgele):.3f}")

# Solda en yakın komşular, sağda art arda ve rastgele çiftler
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
kutular = np.linspace(0.2, 1.0, 81)
axes[0].hist(nn_ayni, bins=kutular, alpha=0.7, label="kendi sınıfındaki en benzeri")
axes[0].hist(nn_farkli, bins=kutular, alpha=0.7, label="başka sınıftaki en benzeri")
axes[0].set_title("Her görüntünün en benzer komşusu")
axes[0].set_xlabel("Kosinüs benzerliği")
axes[0].set_ylabel("Görüntü sayısı")
axes[0].legend(fontsize=8)
# Sağ grafik: art arda çekilen fotoğraflar daha mı benzer?
axes[1].hist(rastgele, bins=kutular, alpha=0.7, density=True, label="aynı sınıf, rastgele çift")
axes[1].hist(ardisik, bins=kutular, alpha=0.7, density=True, label="aynı sınıf, art arda numara")
axes[1].set_title("Art arda çekilen fotoğraflar daha benzer")
axes[1].set_xlabel("Kosinüs benzerliği")
axes[1].set_ylabel("Yoğunluk")
axes[1].legend(fontsize=8)
kaydet(fig, "benzerlik_dagilimi.png")

# %% [markdown]
# ## 7) Eşik seçimi: gözle kontrol
# Aynı sınıftan, farklı benzerlik aralıklarına düşen rastgele çiftler yan yana gösterilir. Eşikler bu paftalara bakılarak seçildi:
# - **0,90 ve üstü:** çiftlerin hepsi aynı nesne (aynı muz, aynı maşa, aynı süt kutusu). Kural 1 için 0,88 seçildi.
# - **0,85–0,90, numaralar uzak:** çoğu aynı nesne değil, aynı türden benzer nesneler (farklı çim yığınları, farklı cam kırıkları).
# - **Art arda numaralı çiftler:** 0,75–0,80 aralığında bile çoğu aynı nesnenin farklı yüzü (zarfın önü ve arkası, tüpün iki yüzü). Kural 2 için 0,70 seçildi.
# - **Numara farkı 4–50, benzerlik 0,83–0,88:** önemli bir kısmı aynı nesne (Plastic_688 ve Plastic_733 aynı ambalaj). Kural 3 bu yüzden var.
#
# Farklı nesneleri yanlışlıkla aynı gruba koymanın zararı küçük: bölme biraz daha temkinli olur. Aynı nesneyi ayrı gruplarda bırakmak ise sızıntıya yol açar. Bu yüzden eşikler bilerek biraz cömert seçildi.

# %%
# Görüntüyü küçük boyda açar (yan yana göstermek için)
def kucuk(dosya, boyut=150):
    with Image.open(DATA_DIR / dosya) as im:
        return im.convert("RGB").resize((boyut, boyut))


def cift_paftasi(satirlar, ad, baslik):
    """satirlar: [(satır başlığı, [(i, j, benzerlik), ...]), ...]; her çift iki görüntü."""
    # Her çift iki sütun kaplar
    n_sutun = max(1, max(len(c) for _, c in satirlar)) * 2
    fig, axes = plt.subplots(len(satirlar), n_sutun, figsize=(n_sutun * 1.25, len(satirlar) * 1.5 + 0.4), squeeze=False)
    for r, (etiket, ciftler) in enumerate(satirlar):
        for k in range(n_sutun):
            axes[r][k].axis("off")
        for k, (i, j, s) in enumerate(ciftler):
            for m, idx in enumerate((i, j)):
                ax = axes[r][2 * k + m]
                ax.imshow(kucuk(df.at[idx, "dosya"]))
                ax.set_title(f"{df.at[idx, 'sinif'][:8]} {df.at[idx, 'no']}" + (f"\n{s:.3f}" if m == 0 else "\n"), fontsize=6.5)
        axes[r][0].text(-0.15, 0.5, etiket, transform=axes[r][0].transAxes, ha="right", va="center", fontsize=8, rotation=90)
    fig.suptitle(baslik, fontsize=10, fontweight="bold")
    fig.tight_layout()
    kaydet(fig, ad)


# Bütün görüntü çiftleri: benzerlikleri, aynı sınıftan olup olmadıkları ve numara farkları
ust_i, ust_j = np.triu_indices(len(df), k=1)  # yalnız i < j çiftleri
ust_s = S[ust_i, ust_j]
ust_ayni = y[ust_i] == y[ust_j]
ust_fark = np.abs(no[ust_i] - no[ust_j])  # dosya numarası farkı
# Her benzerlik aralığından rastgele 6 çift göster
satirlar = []
for alt, ust in [(0.95, 1.01), (0.90, 0.95), (0.85, 0.90), (0.80, 0.85), (0.75, 0.80)]:
    aday = np.nonzero(ust_ayni & (ust_s >= alt) & (ust_s < ust))[0]
    secim = rng.choice(aday, size=min(6, len(aday)), replace=False) if len(aday) else []
    satirlar.append((f"{alt:.2f}-{min(ust, 1):.2f}\n({len(aday)} çift)", [(ust_i[a], ust_j[a], ust_s[a]) for a in secim]))
cift_paftasi(satirlar, "esik_kalibrasyon.png", "Aynı sınıftan çiftler, benzerlik aralığına göre (rastgele 6 çift)")

# art arda numaralı ama benzerliği orta düzeyde olan çiftler
satirlar = []
for alt, ust in [(0.80, 0.85), (0.75, 0.80), (0.70, 0.75), (0.65, 0.70)]:
    aday = [(i, j) for i, j in zip(ardisik_i, ardisik_j) if alt <= S[i, j] < ust]
    secim = [aday[k] for k in rng.choice(len(aday), size=min(6, len(aday)), replace=False)] if aday else []
    satirlar.append((f"{alt:.2f}-{ust:.2f}\n({len(aday)} çift)", [(i, j, S[i, j]) for i, j in secim]))
cift_paftasi(satirlar, "esik_ardisik.png", "Art arda numaralı çiftler, benzerlik aralığına göre")

# numara farkı 4-50 olan, benzerliği 0.83-0.88 arasındaki çiftler (kural 3'ün bandı)
aday = np.nonzero(ust_ayni & (ust_fark > K_ARDISIK) & (ust_fark <= K_YAKIN) & (ust_s >= T_YAKIN) & (ust_s < T_YUKSEK))[0]
secim = rng.choice(aday, size=min(12, len(aday)), replace=False)
ciftler = [(ust_i[a], ust_j[a], ust_s[a]) for a in secim]
cift_paftasi([("1-6", ciftler[:6]), ("7-12", ciftler[6:12])], "esik_yakin_numara.png",
             f"Numara farkı {K_ARDISIK + 1}-{K_YAKIN}, benzerlik {T_YAKIN}-{T_YUKSEK}: rastgele 12 çift ({len(aday)} çift içinden)")

# %% [markdown]
# ## 8) Gruplama
# İki görüntü şu üç durumdan birinde aynı gruba konur:
# 1. benzerlik `T_YUKSEK` (0,88) ya da üstündeyse: sınıfa ve numaraya bakılmaz,
# 2. aynı sınıftalar, numara farkı en fazla `K_ARDISIK` (3) ve benzerlik en az `T_ARDISIK` (0,70) ise,
# 3. aynı sınıftalar, numara farkı en fazla `K_YAKIN` (50) ve benzerlik en az `T_YAKIN` (0,83) ise.
#
# A ile B, B ile C aynı gruptaysa A, B ve C tek grup olur (birleşim-bulma). Sonra iki kontrol yapılır: gözle doğrulanmış aynı-nesne çiftlerinin kaçı yakalandı, ve farklı sınıflardan çok benzer çift var mı (varsa ya etiket hatası ya da çok benzeyen nesneler).

# %%
# Gruplama: başta her görüntü tek başına bir grup
ebeveyn = np.arange(len(df))


# Görüntünün bağlı olduğu grubun başını bulur
def kok(a):
    while ebeveyn[a] != a:
        ebeveyn[a] = ebeveyn[ebeveyn[a]]
        a = ebeveyn[a]
    return a


# İki görüntünün gruplarını birleştirir
def birlestir(a, b):
    ra, rb = kok(a), kok(b)
    if ra != rb:
        ebeveyn[max(ra, rb)] = min(ra, rb)


# Üç kural: hangi fotoğraf çiftleri aynı nesne sayılacak?
kural1 = ust_s >= T_YUKSEK
kural2 = ~kural1 & ust_ayni & (ust_fark <= K_ARDISIK) & (ust_s >= T_ARDISIK)
kural3 = ~kural1 & ~kural2 & ust_ayni & (ust_fark <= K_YAKIN) & (ust_s >= T_YAKIN)
# Kurallardan birine uyan bütün çiftleri birleştir
secilen = np.nonzero(kural1 | kural2 | kural3)[0]
for a, b in zip(ust_i[secilen], ust_j[secilen]):
    birlestir(a, b)
# Her görüntüye grup numarası ver
koku = np.array([kok(i) for i in range(len(df))])
_, df["grup"] = np.unique(koku, return_inverse=True)

# Kontrol: çok benzer ama farklı sınıftan çift var mı?
ciftler_yuksek = list(zip(ust_i[kural1], ust_j[kural1]))
capraz = [(a, b) for a, b in ciftler_yuksek if y[a] != y[b]]
grup_boyut = df.groupby("grup").size()
# Hangi kuralla kaç çift bulundu, kaç grup oluştu?
print(f"Kural 1 (benzerlik ≥ {T_YUKSEK}): {kural1.sum()} çift ({len(capraz)} tanesi farklı sınıflardan)")
print(f"Kural 2 (numara farkı ≤ {K_ARDISIK}, benzerlik ≥ {T_ARDISIK}): {kural2.sum()} çift daha")
print(f"Kural 3 (numara farkı ≤ {K_YAKIN}, benzerlik ≥ {T_YAKIN}): {kural3.sum()} çift daha")
print(f"Grup sayısı: {len(grup_boyut)} | tek başına kalan görüntü: {(grup_boyut == 1).sum()} | "
      f"2+ görüntülü grup: {(grup_boyut > 1).sum()} ({grup_boyut[grup_boyut > 1].sum()} görüntü) | "
      f"en büyük grup: {grup_boyut.max()}")
print("Grup boyutu dağılımı:", grup_boyut.value_counts().sort_index().to_dict())

# Kontrol: gözle doğrulanmış aynı-nesne çiftleri aynı grupta mı?
dosya_no = {d: i for i, d in enumerate(df["dosya"])}
yakalanan = [(a, b) for a, b in DOGRULANMIS_AYNI if df.at[dosya_no[a], "grup"] == df.at[dosya_no[b], "grup"]]
print(f"Gözle doğrulanmış {len(DOGRULANMIS_AYNI)} aynı-nesne çiftinden {len(yakalanan)} tanesi aynı grupta.")
for a, b in DOGRULANMIS_AYNI:
    if (a, b) not in yakalanan:
        print(f"  kaçan: {a} ~ {b} (benzerlik {S[dosya_no[a], dosya_no[b]]:.3f})")

# en büyük gruplar ve farklı sınıflı çiftler
satirlar = []
for g in grup_boyut.sort_values(ascending=False).index[:4]:
    uyeler = df.index[df["grup"] == g].to_numpy()[:12]
    ciftler = [(uyeler[k], uyeler[k + 1], S[uyeler[k], uyeler[k + 1]]) for k in range(0, len(uyeler) - 1, 2)]
    satirlar.append((f"grup {g}\n({grup_boyut[g]} gör.)", ciftler))
cift_paftasi(satirlar, "en_buyuk_gruplar.png", "En büyük 4 grup (ilk 12 üye, ikişer ikişer)")
if capraz:
    secim = sorted(capraz, key=lambda p: -S[p])[:12]
    satirlar = [(f"{k * 6 + 1}-{k * 6 + 6}", [(a, b, S[a, b]) for a, b in secim[k * 6:(k + 1) * 6]])
                for k in range((len(secim) + 5) // 6)]
    cift_paftasi(satirlar, "farkli_sinif_ciftleri.png", f"Farklı sınıflardan çok benzer çiftler (benzerlik ≥ {T_YUKSEK})")

# %% [markdown]
# ## 9) Bölme
# Gruplar eğitim, doğrulama ve test setlerine tek parça hâlinde dağıtılır, bir grup hiçbir zaman bölünmez. Büyük gruplardan başlanır. Her grup, sınıf oranlarını %70 / %15 / %15 hedefine en çok yaklaştıran sete konur (açgözlü atama). Aynı boyuttaki grupların sırası sabit tohumla (42) karıştırılır.
#
# **Neden scikit-learn'ün `StratifiedGroupKFold`'u değil?** Aynı işi yapıyor, ama farklı sürümlerde grupları farklı dağıtabiliyor. Nitekim yerelde ve Colab'da farklı bölme verdi. Bu kısa fonksiyon yalnız numpy'nin sürümler arasında sabit kalan rastgele üretecini kullanıyor, bu yüzden her ortamda aynı sonucu verir.

# %%
def grup_bolme(y, grup, oranlar=ORANLAR, seed=SEED):
    """Grup bazlı, sınıf oranlarını koruyan bölme. Sonuç kütüphane sürümüne bağlı değil."""
    G = np.zeros((grup.max() + 1, y.max() + 1))
    np.add.at(G, (grup, y), 1)                                # her grubun sınıflara göre görüntü sayısı
    sira = np.random.RandomState(seed).permutation(len(G))    # aynı boyuttaki grupların sırasını karıştır
    sira = sira[np.argsort(-G[sira].sum(1), kind="stable")]   # büyük gruplar önce
    hedef = np.outer(oranlar, G.sum(0))                       # her bölüm ve sınıf için hedef görüntü sayısı
    # Bölümlere şu ana kadar konan görüntü sayısı ve her grubun bölümü
    mevcut = np.zeros_like(hedef)
    atama = np.empty(len(G), dtype=int)
    # Grupları sırayla, en çok eksiği olan bölüme koy
    for g in sira:
        acik = np.round(((hedef - mevcut) / hedef * G[g]).sum(1), 9)  # bu grubun sınıflarında her bölümün oransal açığı
        b = int(np.argmax(acik))                              # en çok açığı olan bölüm (eşitlikte ilki)
        atama[g] = b
        mevcut[b] += G[g]
    return BOLUMLER[atama[grup]]


# Bölmeyi yap ve hiçbir grubun iki bölüme düşmediğini doğrula
df["bolum"] = grup_bolme(y, df["grup"].to_numpy())
assert df.groupby("grup")["bolum"].nunique().max() == 1, "Bir grup iki bölüme düşmüş!"

# Tablo: her sınıfın eğitim, doğrulama ve testteki sayısı ve yüzdesi
dagilim = pd.crosstab(df["sinif"], df["bolum"])[["train", "val", "test"]]
yuzde = (100 * dagilim.div(dagilim.sum(axis=1), axis=0)).round(1)
ozet_tablo = dagilim.astype(str) + " (%" + yuzde.astype(str) + ")"
ozet_tablo.loc["TOPLAM"] = [f"{dagilim[b].sum()} (%{100 * dagilim[b].sum() / len(df):.1f})" for b in dagilim.columns]
ozet_tablo.index = [TR.get(i, i) for i in ozet_tablo.index]
goster(ozet_tablo)

# Grafik: sınıfların bölümlere dağılımı
fig, ax = plt.subplots(figsize=(8, 3.8))
sol = np.zeros(len(SINIFLAR))
for bolum, renk in [("train", "#2f7d4f"), ("val", "#e0a800"), ("test", "#1565c0")]:
    ax.barh([TR[c] for c in dagilim.index], yuzde[bolum].values, left=sol, color=renk, label=bolum)
    sol += yuzde[bolum].values
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Sınıf içindeki pay (%)")
ax.set_title("Grup bazlı bölme: her sınıfta eğitim / doğrulama / test payı")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8, frameon=False)
kaydet(fig, "bolme_sinif_paylari.png")

# İki zemin tonu bölümlere dengeli dağılmış mı?
zemin_bolum = (100 * pd.crosstab(df["bolum"], df["zemin"], normalize="index")).round(1).loc[["train", "val", "test"]]
print("Bölümlere göre zemin tonu (%):")
goster(zemin_bolum)

# %% [markdown]
# ## 10) Sızıntı kontrolü
# Her test görüntüsünün eğitim setindeki en benzer görüntüsüne bakılır. Aynı kontrol, gruplara bakmadan yapılan sıradan bir rastgele bölme için de yapılır. Fark, grup bazlı bölmenin neyi önlediğini gösterir.
#
# İki pafta çıkar. Birincisi rastgele bölmede test görüntülerini ve eğitimdeki eşlerini gösterir: çoğu aynı nesne, yani sızıntı. İkincisi grup bazlı bölmede kalan en benzer çiftleri gösterir. Bunlar farklı ama birbirine benzeyen nesneler olmalı (buruşuk kağıtlar, folyo topları gibi).

# %%
def rastgele_bolme(y, oranlar=ORANLAR, seed=SEED):
    """Karşılaştırma için: gruplara bakmayan, sınıf oranlarını koruyan sıradan rastgele bölme."""
    rng = np.random.RandomState(seed)
    bolum = np.empty(len(y), dtype=object)
    # Her sınıfı kendi içinde karıştır, oranlara göre kes
    for c in range(y.max() + 1):
        idx = rng.permutation(np.nonzero(y == c)[0])
        n_val, n_test = round(oranlar[1] * len(idx)), round(oranlar[2] * len(idx))
        bolum[idx[:n_test]] = "test"
        bolum[idx[n_test:n_test + n_val]] = "val"
        bolum[idx[n_test + n_val:]] = "train"
    return bolum.astype(str)


# Grupları hesaba katmayan sıradan bölme (yalnız karşılaştırma için)
bolum_rastgele = rastgele_bolme(y)


# Her test görüntüsünün eğitimdeki en benzer görüntüyle benzerliği
def test_egitim_benzerligi(bolum):
    test_idx = np.nonzero(bolum == "test")[0]
    egitim_idx = np.nonzero(bolum == "train")[0]
    return S[np.ix_(test_idx, egitim_idx)].max(1), test_idx, egitim_idx


# Aynı ölçümü iki bölme için de yap
nn_grup, test_grup, egitim_grup = test_egitim_benzerligi(df["bolum"].to_numpy())
nn_rast, test_rast, egitim_rast = test_egitim_benzerligi(bolum_rastgele)
# Eğitimde çok benzeri olan test görüntülerini dört eşikte say
sizinti = {}
for esik in (0.95, 0.90, 0.85, 0.80):
    sizinti[f">={esik}"] = {"grup_bazli": int((nn_grup >= esik).sum()), "rastgele": int((nn_rast >= esik).sum())}
sizinti_tablo = pd.DataFrame(sizinti).T
sizinti_tablo.index.name = "eğitimde bu kadar benzeri olan test görüntüsü"
goster(sizinti_tablo)

# Grafik: iki bölmede benzerliklerin dağılımı
fig, ax = plt.subplots(figsize=(7, 3.6))
kutular = np.linspace(0.4, 1.0, 61)
ax.hist(nn_rast, bins=kutular, alpha=0.6, label=f"rastgele bölme (test={len(nn_rast)})")
ax.hist(nn_grup, bins=kutular, alpha=0.6, label=f"grup bazlı bölme (test={len(nn_grup)})")
ax.axvline(T_YUKSEK, color="k", ls="--", lw=1)
ax.text(T_YUKSEK, ax.get_ylim()[1] * 0.92, f" {T_YUKSEK}", fontsize=8)
ax.set_xlabel("Test görüntüsünün eğitimdeki en benzer görüntüyle benzerliği")
ax.set_ylabel("Test görüntüsü sayısı")
ax.set_title("Sızıntı kontrolü: grup bazlı bölme çok benzer eşleri ayırıyor")
ax.legend(fontsize=8)
kaydet(fig, "sizinti_kontrolu.png")

# En benzer test-eğitim çiftlerini bulur
def en_benzer_ciftler(nn, test_idx, egitim_idx, n=12):
    es = egitim_idx[S[np.ix_(test_idx, egitim_idx)].argmax(1)]
    return [(test_idx[k], es[k], nn[k]) for k in np.argsort(-nn)[:n]]


# Gözle bakmak için en benzer 12 çift: önce rastgele, sonra grup bazlı bölme
ornekler = en_benzer_ciftler(nn_rast, test_rast, egitim_rast)
cift_paftasi([("1-6", ornekler[:6]), ("7-12", ornekler[6:12])], "rastgele_bolme_sizinti_ornekleri.png",
             "Rastgele bölme: test görüntüsü (sol) ve eğitimdeki en benzer eşi (sağ)")
ornekler = en_benzer_ciftler(nn_grup, test_grup, egitim_grup)
cift_paftasi([("1-6", ornekler[:6]), ("7-12", ornekler[6:12])], "grup_bolme_kalan_ciftler.png",
             "Grup bazlı bölme: test görüntüsü (sol) ve eğitimdeki en benzer eşi (sağ)")

# %% [markdown]
# ## 11) Kaydet
# `splits.csv` sonraki defterlerin girdisi. Eğitim, doğrulama ve test setleri bu dosyadan okunur.
#
# Bütün defterler **aynı** `splits.csv` dosyasını kullanmalı. Projede üretilmiş dosyayı Drive'daki `DersProje/ciktilar` klasörüne koyarsanız defter yeni sonucu onunla karşılaştırır:
# - Birebir aynıysa dosyaya dokunmaz.
# - Fark çıkarsa var olan dosyayı korur, yeni sonucu `splits_yeni.csv` olarak yazar.
#
# Bölme her ortamda aynı çıkacak şekilde yazıldı. Yine de farklı işlemcilerdeki çok küçük sayısal farklar, eşiğe çok yakın bir çifti etkileyebilir.

# %%
# Öbür defterlerin okuyacağı bölme dosyası: splits.csv
cikti = df[["dosya", "sinif", "no", "grup", "bolum", "zemin"]]
splits_yolu = OUT_DIR / "splits.csv"
referans_ile_ayni = None  # karşılaştırılacak dosya yoksa
yaz = True
# Dosya zaten varsa karşılaştır; farklıysa eskisinin üstüne yazma
if splits_yolu.exists():
    eski = pd.read_csv(splits_yolu)
    ayni_dosyalar = list(eski["dosya"]) == list(cikti["dosya"])
    fark = int((eski["bolum"].to_numpy() != cikti["bolum"].to_numpy()).sum()) if ayni_dosyalar else len(cikti)
    referans_ile_ayni = fark == 0
    if fark == 0:
        print("Var olan splits.csv ile birebir aynı sonuç çıktı.")
        yaz = False
        (OUT_DIR / "splits_yeni.csv").unlink(missing_ok=True)  # önceki bir denemeden kalan dosyayı temizle
    else:
        splits_yolu = OUT_DIR / "splits_yeni.csv"
        print(f"Var olan splits.csv'den {fark} görüntünün bölümü farklı. Var olan dosya korunuyor, yeni sonuç: {splits_yolu.name}")
if yaz:
    cikti.to_csv(splits_yolu, index=False, encoding="utf-8")

# Kullanılan eşikleri ve sayıları ayrıca kaydet
ozet = {
    "tarih": time.strftime("%Y-%m-%d %H:%M"),
    "ortam": "colab" if IN_COLAB else "yerel",
    "surumler": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__},
    "model": "torchvision MobileNetV2 IMAGENET1K_V2 (sınıflandırma katmanı çıkarıldı, 1280 boyut)",
    # Gruplama eşikleri ve bölme ayarları
    "kurallar": {"T_YUKSEK": T_YUKSEK, "T_ARDISIK": T_ARDISIK, "K_ARDISIK": K_ARDISIK,
                 "T_YAKIN": T_YAKIN, "K_YAKIN": K_YAKIN},
    "bolme": {"yontem": "grup_bolme: açgözlü, grup bazlı, sınıf oranlarını koruyan (sürümden bağımsız)",
              "oranlar": dict(zip(BOLUMLER.tolist(), ORANLAR)), "seed": SEED},
    "referans_splits_ile_ayni": referans_ile_ayni,
    # Kaç grup oluştu, hangi kural kaç çift buldu?
    "goruntu": int(len(df)),
    "grup_sayisi": int(df["grup"].nunique()),
    "coklu_grup_sayisi": int((grup_boyut > 1).sum()),
    "coklu_gruptaki_goruntu": int(grup_boyut[grup_boyut > 1].sum()),
    "en_buyuk_grup": int(grup_boyut.max()),
    "cift_kural1": int(kural1.sum()),
    "cift_kural1_farkli_sinif": len(capraz),
    "cift_kural2": int(kural2.sum()),
    "cift_kural3": int(kural3.sum()),
    "dogrulanmis_ayni_yakalanan": f"{len(yakalanan)}/{len(DOGRULANMIS_AYNI)}",
    "bolum_sayilari": df["bolum"].value_counts().to_dict(),
    "sinif_bolum": dagilim.to_dict(orient="index"),
    "zemin_kume_merkezleri": [round(float(m), 2) for m in merkez],
    "sizinti": sizinti,
    "farkli_sinif_ciftleri": [[df.at[a, "dosya"], df.at[b, "dosya"], round(float(S[a, b]), 4)]
                              for a, b in sorted(capraz, key=lambda p: -S[p])],
}
# Özeti dosyaya yaz
(OUT_DIR / "gruplama_ozet.json").write_text(
    json.dumps(ozet, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
    encoding="utf-8")
print("Bölümler:", ozet["bolum_sayilari"])
print("Çıktılar bu klasörde:", OUT_DIR)
