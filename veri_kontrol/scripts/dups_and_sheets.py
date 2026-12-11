"""Yakin kopya analizi (pHash/dHash Hamming) ve gorsel kontrol paftalari.

Kullanim: py -I dups_and_sheets.py <images.csv> <veri_koku> <cikti_klasoru>
"""
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

csv_path, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)

with open(csv_path, encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
n = len(rows)
ph = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
dh = np.array([int(r["dhash"], 16) for r in rows], dtype=np.uint64)
cls = np.array([r["class"] for r in rows])

# --- cift cift Hamming uzakliklari (ust ucgen) ---
pairs = []  # (pd, dd, i, j)
hist_p = Counter()
CH = 400
for s in range(0, n, CH):
    e = min(n, s + CH)
    dp = np.bitwise_count(ph[s:e, None] ^ ph[None, :]).astype(np.int16)
    dd = np.bitwise_count(dh[s:e, None] ^ dh[None, :]).astype(np.int16)
    for li in range(e - s):
        i = s + li
        row_p = dp[li, i + 1:]
        row_d = dd[li, i + 1:]
        # min uzaklik histogrami icin
        hist_p.update(row_p[row_p <= 16].tolist())
        idx = np.nonzero((row_p <= 12) | (row_d <= 8))[0]
        for k in idx:
            j = i + 1 + int(k)
            pairs.append((int(row_p[k]), int(row_d[k]), i, j))

# her goruntunun en yakin komsusu (pHash)
nn = np.full(n, 64, dtype=np.int16)
for s in range(0, n, CH):
    e = min(n, s + CH)
    dp = np.bitwise_count(ph[s:e, None] ^ ph[None, :]).astype(np.int16)
    for li in range(e - s):
        dp[li, s + li] = 64
    nn[s:e] = dp.min(1)

res = {"n": n, "pair_counts_phash_le": {}, "pair_counts_both_le": {}, "nn_phash_hist": Counter(nn.tolist())}
for t in (0, 2, 4, 6, 8, 10, 12):
    res["pair_counts_phash_le"][t] = sum(1 for p in pairs if p[0] <= t)
    sel = [p for p in pairs if p[0] <= t and p[1] <= t + 2]
    res["pair_counts_both_le"][t] = {
        "pairs": len(sel),
        "cross_class": sum(1 for p in sel if cls[p[2]] != cls[p[3]]),
        "images_involved": len({p[2] for p in sel} | {p[3] for p in sel}),
    }


def components(sel):
    parent = list(range(n))

    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in sel:
        a, b = f(p[2]), f(p[3])
        if a != b:
            parent[a] = b
    groups = defaultdict(list)
    for p in sel:
        groups[f(p[2])].append(p[2])
        groups[f(p[2])].append(p[3])
    return [sorted(set(g)) for g in groups.values()]


for t in (4, 8):
    sel = [p for p in pairs if p[0] <= t and p[1] <= t + 2]
    comps = components(sel)
    res[f"groups_t{t}"] = {
        "n_groups": len(comps),
        "size_hist": Counter(len(c) for c in comps),
        "largest": [[rows[i]["file"] for i in c][:12] for c in sorted(comps, key=len, reverse=True)[:5]],
    }

pairs.sort()
res["closest_pairs"] = [
    {"pd": p[0], "dd": p[1], "a": rows[p[2]]["file"], "b": rows[p[3]]["file"]} for p in pairs[:60]
]
with open(os.path.join(out, "dups.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "closest_pairs"}, ensure_ascii=False, indent=2, default=str))
print("closest 25:")
for p in res["closest_pairs"][:25]:
    print(p)

# --- paftalar ---
T = 128


def thumb(i, caption=None):
    with Image.open(os.path.join(root, rows[i]["file"])) as im:
        t = im.convert("RGB").resize((T, T), Image.LANCZOS)
    if caption:
        d = ImageDraw.Draw(t)
        d.rectangle([0, T - 14, T, T], fill=(0, 0, 0))
        d.text((2, T - 13), caption[:21], fill=(255, 255, 0))
    return t


def sheet(items, ncol, path, title=None):
    nrow = (len(items) + ncol - 1) // ncol
    top = 18 if title else 0
    img = Image.new("RGB", (ncol * (T + 4) + 4, nrow * (T + 4) + 4 + top), (255, 255, 255))
    d = ImageDraw.Draw(img)
    if title:
        d.text((4, 3), title, fill=(0, 0, 0))
    for k, (i, cap) in enumerate(items):
        r, c = divmod(k, ncol)
        img.paste(thumb(i, cap), (4 + c * (T + 4), top + 4 + r * (T + 4)))
    img.save(path)


rnd = random.Random(42)
by_cls = defaultdict(list)
for i, r in enumerate(rows):
    by_cls[r["class"]].append(i)

# 1) sinif basina rastgele 8 ornek
items = []
for c in sorted(by_cls):
    for i in rnd.sample(by_cls[c], 8):
        items.append((i, c))
sheet(items, 8, os.path.join(out, "s1_random_per_class.png"), "Rastgele 8 ornek / sinif (seed 42)")

# 2) ardisik dosya numaralari (ayni nesne tekrar ediyor mu?)
for c in ("Plastic", "Cardboard", "Metal", "Glass"):
    if c not in by_cls:
        continue
    idx = sorted(by_cls[c], key=lambda i: int(rows[i]["num"] or 0))[:32]
    sheet([(i, os.path.basename(rows[i]["file"])) for i in idx], 8,
          os.path.join(out, f"s2_sequential_{c}.png"), f"{c}: ilk 32 dosya, numara sirasiyla")


# 3) kalite uclari
def extreme(key, rev, k=16):
    idx = sorted(range(n), key=lambda i: float(rows[i][key]), reverse=rev)[:k]
    return [(i, f"{rows[i]['class'][:9]} {float(rows[i][key]):.0f}") for i in idx]


sheet(extreme("lap_var", False), 8, os.path.join(out, "s3_blurriest.png"), "En bulanik 16 (Laplacian varyansi en dusuk)")
sheet(extreme("brightness", False), 8, os.path.join(out, "s3_darkest.png"), "En karanlik 16 (ortalama parlaklik)")
sheet(extreme("brightness", True), 8, os.path.join(out, "s3_brightest.png"), "En parlak 16")
sheet(extreme("noise_sigma", True), 8, os.path.join(out, "s3_noisiest.png"), "En gurultulu 16 (Immerkaer sigma)")

# 4) en yakin ciftler (yan yana)
items = []
for p in pairs[:24]:
    items.append((p[2], f"{p[0]}/{p[1]} {os.path.basename(rows[p[2]]['file'])}"))
    items.append((p[3], os.path.basename(rows[p[3]]["file"])))
sheet(items, 8, os.path.join(out, "s4_closest_pairs.png"), "En yakin 24 cift (pHash/dHash uzakligi)")

# 5) kalibrasyon: pHash 6-10 araligindan rastgele ciftler
mid = [p for p in pairs if 6 <= p[0] <= 10]
rnd.shuffle(mid)
items = []
for p in mid[:16]:
    items.append((p[2], f"{p[0]}/{p[1]} {os.path.basename(rows[p[2]]['file'])}"))
    items.append((p[3], os.path.basename(rows[p[3]]["file"])))
if items:
    sheet(items, 8, os.path.join(out, "s5_mid_pairs.png"), "pHash 6-10 araligindan rastgele 16 cift")
print("paftalar yazildi:", sorted(f for f in os.listdir(out) if f.endswith(".png")))
