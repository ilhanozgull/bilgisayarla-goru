"""Bir .ipynb defterinin kod hücrelerini sırayla, tek bir ortamda çalıştırır (Jupyter kurmadan test için).

Kullanim: .venv/Scripts/python.exe tools/defter_calistir.py notebooks/01_veri_hazirlama.ipynb
Defterin kendi klasöründe çalışır; __file__ tanımlı değildir (gerçek defterdeki gibi).
"""
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

defter = Path(sys.argv[1]).resolve()
hucreler = json.loads(defter.read_text(encoding="utf-8"))["cells"]
os.chdir(defter.parent)
ortam = {"__name__": "__main__"}
kod_hucreleri = [h for h in hucreler if h["cell_type"] == "code"]
t_bas = time.time()
for k, h in enumerate(kod_hucreleri, 1):
    kaynak = "".join(h["source"])
    t0 = time.time()
    print(f"\n===== hücre {k}/{len(kod_hucreleri)} =====", flush=True)
    exec(compile(kaynak, f"{defter.name}[hücre {k}]", "exec"), ortam)
    print(f"----- hücre {k} bitti: {time.time() - t0:.1f} sn", flush=True)
print(f"\nTüm hücreler hatasız çalıştı: {time.time() - t_bas:.0f} sn")
