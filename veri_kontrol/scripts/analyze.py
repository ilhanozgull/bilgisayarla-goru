"""RealWaste veri seti denetimi: sayim, format, bozuk dosya, EXIF, kalite olcumleri, hash.

Kullanim: py -I analyze.py <veri_koku> <cikti_klasoru>
<veri_koku> altinda her sinif bir klasor olmali.
"""
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy import fft, ndimage

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
# libjpeg standart parlaklik nicemleme tablosu (kalite tahmini icin)
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(bool(b))
    return v


def phash(gray):
    a = np.asarray(gray.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = fft.dctn(a, type=2)[:8, :8]
    return bits_to_int((d > np.median(d)).flatten())


def dhash(gray):
    a = np.asarray(gray.resize((9, 8), Image.LANCZOS), dtype=np.float64)
    return bits_to_int((a[:, 1:] > a[:, :-1]).flatten())


def jpeg_quality(im):
    q = getattr(im, "quantization", None)
    if not q or 0 not in q:
        return None
    t = np.array(q[0], dtype=np.float64)
    if t.size != 64:
        return None
    # Pillow tabloyu zigzag sirasinda verir; standart tablo dogal sirada.
    # Ortalama oran sira farkina cok duyarli degil, kaba tahmin icin yeterli.
    s = float(np.mean(t / STD_LUMA) * 100.0)
    if s <= 0:
        return None
    qual = (200.0 - s) / 2.0 if s <= 100 else 5000.0 / s
    return round(max(1.0, min(100.0, qual)), 1)


classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
rows, problems, non_images = [], [], []
exif_tag_counter = Counter()
make_model = Counter()

for cls in classes:
    cdir = os.path.join(root, cls)
    for dirpath, _, files in os.walk(cdir):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMG_EXT:
                non_images.append(os.path.relpath(p, root))
                continue
            rec = {"class": cls, "file": os.path.relpath(p, root), "bytes": os.path.getsize(p)}
            try:
                with open(p, "rb") as fh:
                    rec["md5"] = hashlib.md5(fh.read()).hexdigest()
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    im.load()
                    rec["format"] = im.format
                    rec["mode"] = im.mode
                    rec["w"], rec["h"] = im.size
                    rec["jpeg_q"] = jpeg_quality(im)
                    rec["progressive"] = bool(im.info.get("progressive") or im.info.get("progression"))
                    rec["icc"] = "icc_profile" in im.info
                    exif = im.getexif()
                    rec["exif_n"] = len(exif)
                    for k in exif.keys():
                        exif_tag_counter[k] += 1
                    mk, md = exif.get(271), exif.get(272)
                    rec["make"] = str(mk).strip() if mk else ""
                    rec["model"] = str(md).strip() if md else ""
                    rec["datetime"] = str(exif.get(306, "")).strip()
                    rec["software"] = str(exif.get(305, "")).strip()
                    if mk or md:
                        make_model[(rec["make"], rec["model"])] += 1
                    rgb = im.convert("RGB")
                arr = np.asarray(rgb, dtype=np.float64)
                gray_img = rgb.convert("L")
                g = np.asarray(gray_img, dtype=np.float64)
                H, W = g.shape
                rec["mean_r"], rec["mean_g"], rec["mean_b"] = [round(float(x), 2) for x in arr.reshape(-1, 3).mean(0)]
                ch_diff = max(np.abs(arr[..., 0] - arr[..., 1]).mean(), np.abs(arr[..., 1] - arr[..., 2]).mean())
                rec["is_gray"] = bool(ch_diff < 1.0)
                rec["brightness"] = round(float(g.mean()), 2)
                rec["contrast"] = round(float(g.std()), 2)
                rec["lap_var"] = round(float(ndimage.laplace(g).var()), 2)
                conv = ndimage.convolve(g, IMMERKAER, mode="reflect")[1:-1, 1:-1]
                rec["noise_sigma"] = round(float(np.abs(conv).sum() * math.sqrt(0.5 * math.pi) / (6.0 * (W - 2) * (H - 2))), 3)
                rec["clip_dark"] = round(float((g <= 5).mean()), 4)
                rec["clip_bright"] = round(float((g >= 250).mean()), 4)
                rec["phash"] = format(phash(gray_img), "016x")
                rec["dhash"] = format(dhash(gray_img), "016x")
                m = re.search(r"(\d+)(?=\.[^.]+$)", fn)
                rec["num"] = int(m.group(1)) if m else None
            except Exception as e:  # bozuk / okunamayan dosya
                problems.append({"file": rec["file"], "error": f"{type(e).__name__}: {e}"})
                continue
            rows.append(rec)

# --- CSV ---
fields = ["class", "file", "bytes", "md5", "format", "mode", "w", "h", "jpeg_q", "progressive", "icc",
          "exif_n", "make", "model", "datetime", "software", "mean_r", "mean_g", "mean_b", "is_gray",
          "brightness", "contrast", "lap_var", "noise_sigma", "clip_dark", "clip_bright", "phash", "dhash", "num"]
with open(os.path.join(out, "images.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in fields})


def q(vals, ps=(0, 1, 5, 25, 50, 75, 95, 99, 100)):
    a = np.array(vals, dtype=np.float64)
    return {f"p{p}": round(float(np.percentile(a, p)), 3) for p in ps} | {"mean": round(float(a.mean()), 3)}


per_class = defaultdict(list)
for r in rows:
    per_class[r["class"]].append(r)

summary = {
    "root": root,
    "n_images_ok": len(rows),
    "n_problems": len(problems),
    "problems": problems[:50],
    "non_image_files": non_images[:50],
    "n_non_image_files": len(non_images),
    "classes": {c: len(per_class[c]) for c in classes},
    "formats": Counter(r["format"] for r in rows),
    "modes": Counter(r["mode"] for r in rows),
    "sizes": Counter(f'{r["w"]}x{r["h"]}' for r in rows).most_common(20),
    "n_distinct_sizes": len({(r["w"], r["h"]) for r in rows}),
    "extensions": Counter(os.path.splitext(r["file"])[1].lower() for r in rows),
    "gray_images": sum(r["is_gray"] for r in rows),
    "with_exif": sum(1 for r in rows if r["exif_n"] > 0),
    "exif_tags_top": exif_tag_counter.most_common(20),
    "make_model": [[f"{a} {b}".strip(), n] for (a, b), n in make_model.most_common(20)],
    "with_datetime": sum(1 for r in rows if r["datetime"]),
    "software": Counter(r["software"] for r in rows if r["software"]).most_common(10),
    "icc": sum(r["icc"] for r in rows),
    "progressive": sum(r["progressive"] for r in rows),
    "jpeg_quality": q([r["jpeg_q"] for r in rows if r["jpeg_q"] is not None]) if any(r["jpeg_q"] for r in rows) else None,
    "bytes": q([r["bytes"] for r in rows]),
    "brightness": q([r["brightness"] for r in rows]),
    "contrast": q([r["contrast"] for r in rows]),
    "lap_var": q([r["lap_var"] for r in rows]),
    "noise_sigma": q([r["noise_sigma"] for r in rows]),
    "clip_dark_gt5pct": sum(1 for r in rows if r["clip_dark"] > 0.05),
    "clip_bright_gt5pct": sum(1 for r in rows if r["clip_bright"] > 0.05),
    "exact_dup_groups": None,
    "per_class_quality": {
        c: {
            "n": len(v),
            "brightness_med": round(float(np.median([r["brightness"] for r in v])), 1),
            "lap_var_med": round(float(np.median([r["lap_var"] for r in v])), 1),
            "noise_med": round(float(np.median([r["noise_sigma"] for r in v])), 2),
            "num_min": min((r["num"] for r in v if r["num"] is not None), default=None),
            "num_max": max((r["num"] for r in v if r["num"] is not None), default=None),
            "num_missing": (lambda nums: (max(nums) - min(nums) + 1 - len(set(nums))) if nums else None)(
                [r["num"] for r in v if r["num"] is not None]),
        } for c, v in per_class.items()
    },
}
md5_groups = defaultdict(list)
for r in rows:
    md5_groups[r["md5"]].append(r["file"])
dups = [g for g in md5_groups.values() if len(g) > 1]
summary["exact_dup_groups"] = len(dups)
summary["exact_dup_examples"] = dups[:20]
summary["exact_dup_cross_class"] = sum(1 for g in dups if len({f.split(os.sep)[0] for f in g}) > 1)

with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
