"""Zemin rengi (kisa yol riski) ve ardisik dosya benzerligi (sizinti riski) analizi.

Kullanim: py -I background_and_seq.py <images.csv> <veri_koku> <cikti_klasoru>
"""
import csv
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

csv_path, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
with open(csv_path, encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))

# --- 1) Zemin: 24 px'lik kenar seridinin ortalama rengi ---
B = 24
bg = []
for r in rows:
    with Image.open(os.path.join(root, r["file"])) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float64)
    ring = np.concatenate([a[:B].reshape(-1, 3), a[-B:].reshape(-1, 3),
                           a[B:-B, :B].reshape(-1, 3), a[B:-B, -B:].reshape(-1, 3)])
    m = np.median(ring, axis=0)
    bg.append(m)
bg = np.array(bg)
blue_minus_red = bg[:, 2] - bg[:, 0]
lum = bg.mean(1)

# iki kumeye ayir (1B k-means, mavi-kirmizi farki uzerinden)
c = np.percentile(blue_minus_red, [20, 80]).astype(float)
for _ in range(50):
    lab = (np.abs(blue_minus_red - c[0]) > np.abs(blue_minus_red - c[1])).astype(int)
    c = np.array([blue_minus_red[lab == k].mean() for k in (0, 1)])
cut = float(c.mean())
is_blue = blue_minus_red > cut

classes = sorted({r["class"] for r in rows})
per_class = {}
for cl in classes:
    idx = [i for i, r in enumerate(rows) if r["class"] == cl]
    per_class[cl] = {
        "n": len(idx),
        "blue_bg_pct": round(100.0 * float(is_blue[idx].mean()), 1),
        "bg_b_minus_r_median": round(float(np.median(blue_minus_red[idx])), 1),
        "bg_luminance_median": round(float(np.median(lum[idx])), 1),
    }

# zemin renginden sinif tahmini ne kadar mumkun? (yalniz 3 sayi: kenar R,G,B)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
y = np.array([r["class"] for r in rows])
skf = StratifiedKFold(5, shuffle=True, random_state=0)
rf = cross_val_score(RandomForestClassifier(300, random_state=0, n_jobs=-1), bg, y, cv=skf, scoring="accuracy")
dm = cross_val_score(DummyClassifier(strategy="most_frequent"), bg, y, cv=skf, scoring="accuracy")
rf_f1 = cross_val_score(RandomForestClassifier(300, random_state=0, n_jobs=-1), bg, y, cv=skf, scoring="f1_macro")

# --- 2) Ardisik dosyalar daha mi benzer? (pHash) ---
ph = {}
for r in rows:
    ph[(r["class"], int(r["num"]))] = int(r["phash"], 16)


def ham(a, b):
    return bin(a ^ b).count("1")


rnd = random.Random(0)
seq_d, rand_d, gap_d = [], [], defaultdict(list)
for cl in classes:
    nums = sorted(k[1] for k in ph if k[0] == cl)
    for n_ in nums:
        for gap in (1, 2, 3, 5, 10, 50):
            if (cl, n_ + gap) in ph:
                gap_d[gap].append(ham(ph[(cl, n_)], ph[(cl, n_ + gap)]))
        a, b = rnd.sample(nums, 2)
        rand_d.append(ham(ph[(cl, a)], ph[(cl, b)]))

seq = {
    "random_within_class_mean": round(float(np.mean(rand_d)), 2),
    "random_within_class_le10_pct": round(100 * float(np.mean(np.array(rand_d) <= 10)), 2),
}
for gap, v in sorted(gap_d.items()):
    seq[f"gap{gap}_mean"] = round(float(np.mean(v)), 2)
    seq[f"gap{gap}_le10_pct"] = round(100 * float(np.mean(np.array(v) <= 10)), 2)

res = {
    "bg_cluster_cut_b_minus_r": round(cut, 1),
    "bg_cluster_centers": [round(float(x), 1) for x in c],
    "blue_bg_total_pct": round(100.0 * float(is_blue.mean()), 1),
    "per_class": per_class,
    "bg_only_classifier_acc_mean": round(float(rf.mean()), 3),
    "bg_only_classifier_f1_macro_mean": round(float(rf_f1.mean()), 3),
    "majority_baseline_acc": round(float(dm.mean()), 3),
    "sequential_phash": seq,
}
with open(os.path.join(out, "background_seq.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))

# --- pafta: mavi zemin ve gri zemin ornekleri ---
T = 128
blue_idx = [i for i in range(len(rows)) if is_blue[i]]
gray_idx = [i for i in range(len(rows)) if not is_blue[i]]
rr = random.Random(7)
pick = rr.sample(blue_idx, 8) + rr.sample(gray_idx, 8)
img = Image.new("RGB", (8 * (T + 4) + 4, 2 * (T + 4) + 22), "white")
d = ImageDraw.Draw(img)
d.text((4, 3), "Ust sira: 'mavi' zemin kumesi, alt sira: 'gri' zemin kumesi", fill="black")
for k, i in enumerate(pick):
    with Image.open(os.path.join(root, rows[i]["file"])) as im:
        t = im.convert("RGB").resize((T, T))
    dd = ImageDraw.Draw(t)
    dd.rectangle([0, T - 14, T, T], fill="black")
    dd.text((2, T - 13), rows[i]["class"][:18], fill=(255, 255, 0))
    r_, c_ = divmod(k, 8)
    img.paste(t, (4 + c_ * (T + 4), 22 + r_ * (T + 4)))
img.save(os.path.join(out, "s6_background_clusters.png"))
