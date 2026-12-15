"""Zemin testi, 1. adım: test görüntülerinde nesne bölgesini bulur (renk için GrabCut + kenar bilgisi).

Zemin rengi görüntünün kenar şeridinden öğrenilir. Nesnesi kenara taşan (ör. çim yığını) ya da
maskesi çok küçük/büyük çıkan görüntüler teste alınmaz, çünkü orada zemin/nesne ayrımı güvenilir değil.

Çalıştırma: .venv\\Scripts\\python.exe tools\\zemin_testi_maske.py <çıktı klasörü>
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parent.parent
CIKTI = Path(sys.argv[1])
N, SERIT = 224, 12
EN_AZ, EN_COK, KENAR_TASMA = 0.02, 0.70, 0.08
cv2.setRNGSeed(42)


def buyukleri_tut(m: np.ndarray, en_az: int) -> np.ndarray:
    n, etiket, st, _ = cv2.connectedComponentsWithStats(m)
    return np.isin(etiket, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= en_az]).astype(np.uint8)


def maske_bul(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    serit = np.ones((N, N), bool)
    serit[SERIT:-SERIT, SERIT:-SERIT] = False
    orta = np.median(lab[serit], axis=0)
    yayilim = np.median(np.abs(lab[serit] - orta), axis=0) * 1.48 + 2
    uzak = np.sqrt((((lab - orta) / yayilim) ** 2).sum(2))
    m = np.full((N, N), cv2.GC_PR_BGD, np.uint8)
    m[uzak > 4] = cv2.GC_PR_FGD
    m[:3], m[-3:], m[:, :3], m[:, -3:] = (cv2.GC_BGD,) * 4
    m[uzak > 12] = cv2.GC_PR_FGD  # kenara taşan nesneyi de yakala
    f = np.zeros((N, N), np.uint8)
    if (m == cv2.GC_PR_FGD).sum() >= 50:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        f = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        f = cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Beyaz ve şeffaf nesneler renkle ayrılmıyor: kenar (gradyan) bilgisini de kat. Eşik zeminin kendi dokusundan.
    gri = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.5).astype(np.float32)
    egim = np.hypot(cv2.Sobel(gri, cv2.CV_32F, 1, 0), cv2.Sobel(gri, cv2.CV_32F, 0, 1))
    kenarlar = (egim > max(14.0, 1.2 * np.percentile(egim[serit], 97))).astype(np.uint8)
    kanit = buyukleri_tut(kenarlar, 60) | buyukleri_tut(f, 40)
    kanit = cv2.morphologyEx(kanit, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    n, etiket, st, _ = cv2.connectedComponentsWithStats(kanit)
    if n < 2:
        return np.zeros((N, N), bool)
    alan = st[1:, cv2.CC_STAT_AREA]
    f = np.zeros((N, N), np.uint8)
    for i, al in enumerate(alan):  # her parçanın dışbükey zarfı: nesnenin içi eksik kalmasın
        if al >= 0.15 * alan.max():
            dis, _ = cv2.findContours((etiket == i + 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(f, [cv2.convexHull(np.vstack(dis))], -1, 1, -1)
    return cv2.dilate(f, np.ones((5, 5), np.uint8)).astype(bool)


satirlar = [s for s in csv.DictReader(open(KOK / "ciktilar" / "splits.csv", encoding="utf-8")) if s["bolum"] == "test"]
maskeler, uygun, nesnesiz = [], [], []
for s in satirlar:
    r = Image.open(KOK / "data" / "realwaste" / "RealWaste" / s["dosya"]).convert("RGB")
    rgb = np.asarray(r.resize((N, N), Image.BILINEAR, reducing_gap=None))  # uygulamadaki ön işleme
    f = maske_bul(rgb)
    kenar = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]]).mean()
    maskeler.append(f)
    # nesnenin yeri çevresindeki zeminle doldurulur (nesne silinmiş görüntü)
    nesnesiz.append(cv2.inpaint(rgb, cv2.dilate(f.astype(np.uint8), np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA))
    uygun.append(EN_AZ <= f.mean() <= EN_COK and kenar <= KENAR_TASMA)
np.savez_compressed(CIKTI / "maskeler.npz", maske=np.array(maskeler), uygun=np.array(uygun), nesnesiz=np.array(nesnesiz), dosya=np.array([s["dosya"] for s in satirlar]))
print("uygun", sum(uygun), "/", len(uygun))
for c in sorted({s["sinif"] for s in satirlar}):
    k = [u for s, u in zip(satirlar, uygun) if s["sinif"] == c]
    print(f"  {c:20s} {sum(k)}/{len(k)}")

rng = np.random.default_rng(42)
for ad, secim in (("uygun", np.flatnonzero(uygun)), ("elenen", np.flatnonzero(~np.array(uygun)))):
    kutu = []
    for i in rng.choice(secim, min(60, len(secim)), replace=False):
        r = Image.open(KOK / "data" / "realwaste" / "RealWaste" / satirlar[i]["dosya"]).convert("RGB")
        a = np.asarray(r.resize((N, N), Image.BILINEAR)).copy()
        a[~maskeler[i]] = (a[~maskeler[i]] * 0.25 + np.array([190, 0, 190]) * 0.75).astype(np.uint8)
        kutu.append(cv2.resize(a, (150, 150)))
    while len(kutu) % 12:
        kutu.append(np.zeros((150, 150, 3), np.uint8))
    Image.fromarray(np.vstack([np.hstack(kutu[j:j + 12]) for j in range(0, len(kutu), 12)])).save(CIKTI / f"pafta_{ad}.jpg")
