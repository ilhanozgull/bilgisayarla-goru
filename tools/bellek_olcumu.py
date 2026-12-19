"""Uygulamadaki TFLite modelinin BİLGİSAYARDA kullandığı belleği ölçer (Windows).

Telefon ölçümü değildir. Sürecin belleği üç anda okunur: model yüklenmeden önce, yüklendikten sonra ve
10 tahminden sonra. Ölçüm ayrı süreçlerde 3 kez yapılır, ortanca yazılır.
Çıktı: ciktilar/bellek_olcumu.json

Çalıştırma (başka ağır iş çalışmazken): sunucu\\.venv\\Scripts\\python.exe tools\\bellek_olcumu.py
"""

import ctypes
import json
import statistics
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
MODEL = KOK / "web" / "model" / "model_float16.tflite"


class Bellek(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (ad, ctypes.c_size_t) for ad in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                         "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                         "PrivateUsage")]


def oku():
    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Bellek), wintypes.DWORD]
    b = Bellek()
    b.cb = ctypes.sizeof(b)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(b), b.cb):
        raise OSError("bellek okunamadı")
    return {"calisma_kumesi_mb": b.WorkingSetSize / 1e6, "ozel_mb": b.PrivateUsage / 1e6, "tepe_mb": b.PeakWorkingSetSize / 1e6}


def tek_olcum():
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    once = oku()
    m = Interpreter(model_path=str(MODEL), num_threads=4)
    m.allocate_tensors()
    yuklu = oku()
    gi = m.get_input_details()[0]["index"]
    x = np.random.default_rng(0).integers(0, 256, (1, 224, 224, 3)).astype(np.float32)
    for _ in range(10):
        m.set_tensor(gi, x)
        m.invoke()
    return {"once": once, "model_yuklendi": yuklu, "on_tahminden_sonra": oku()}


if "--tek" in sys.argv:
    print(json.dumps(tek_olcum()))
    sys.exit()

olcumler = [json.loads(subprocess.run([sys.executable, __file__, "--tek"], capture_output=True, text=True, check=True).stdout) for _ in range(3)]
ortanca = {an: {k: round(statistics.median(o[an][k] for o in olcumler), 1) for k in olcumler[0][an]} for an in olcumler[0]}
artis = {k: round(ortanca["on_tahminden_sonra"][k] - ortanca["once"][k], 1) for k in ("calisma_kumesi_mb", "ozel_mb")}
sonuc = {"yer": "bilgisayar (Windows, işlemci, 4 iş parçacığı); telefonda ölçülmedi", "model": "web/model/model_float16.tflite (v3)",
         "olcum_sayisi": 3, "ortanca": ortanca, "modelin_getirdigi_artis": artis}
(KOK / "ciktilar" / "bellek_olcumu.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
