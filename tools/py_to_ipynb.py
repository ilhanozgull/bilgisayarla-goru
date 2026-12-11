"""'# %%' hücre işaretli bir .py dosyasını Jupyter/Colab defterine (.ipynb) çevirir.

Kullanim: py -I tools/py_to_ipynb.py notebooks/01_veri_hazirlama.py [--gpu]
Çıktı aynı klasöre, aynı adla .ipynb olarak yazılır. Ek kütüphane gerekmez.
--gpu: defter Colab'da açılınca çalışma zamanı türü olarak T4 GPU seçilir.
"""
import hashlib
import json
import sys
from pathlib import Path

GPU = "--gpu" in sys.argv[2:]
kaynak = Path(sys.argv[1])
hedef = kaynak.with_suffix(".ipynb")
satirlar = kaynak.read_text(encoding="utf-8").splitlines()

hucreler, tur, govde = [], None, []


def bitir():
    if tur is None:
        return
    metin = list(govde)
    while metin and not metin[-1].strip():
        metin.pop()
    while metin and not metin[0].strip():
        metin.pop(0)
    if not metin:
        return
    if tur == "markdown":
        metin = [s[2:] if s.startswith("# ") else s.lstrip("#") for s in metin]
    kaynak_listesi = [s + "\n" for s in metin[:-1]] + [metin[-1]]
    hid = hashlib.md5(("".join(kaynak_listesi) + str(len(hucreler))).encode("utf-8")).hexdigest()[:8]
    hucre = {"cell_type": tur, "id": hid, "metadata": {}, "source": kaynak_listesi}
    if tur == "code":
        hucre.update({"execution_count": None, "outputs": []})
    hucreler.append(hucre)


for satir in satirlar:
    if satir.startswith("# %%"):
        bitir()
        tur = "markdown" if "[markdown]" in satir else "code"
        govde = []
    else:
        govde.append(satir)
bitir()

defter = {
    "cells": hucreler,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "name": hedef.name},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
if GPU:
    defter["metadata"]["accelerator"] = "GPU"
    defter["metadata"]["colab"]["gpuType"] = "T4"
hedef.write_text(json.dumps(defter, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"{hedef} yazıldı: {len(hucreler)} hücre "
      f"({sum(h['cell_type'] == 'code' for h in hucreler)} kod, {sum(h['cell_type'] == 'markdown' for h in hucreler)} metin)")
