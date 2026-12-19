"""47 yeni ev fotoğrafında modelleri fotoğraf ve nesne bazında karşılaştırır.

McNemar testi her fotoğrafı bağımsız sayar; oysa aynı nesnenin birkaç fotoğrafı var. Bu yüzden nesne başına doğruluk da
karşılaştırılır (iki yönlü işaret testi). Girdi: ciktilar/telefon_yeni_tahminleri.csv ve telefon_yeni_etiketleri.csv.
Çıktı: ciktilar/telefon_yeni_nesne_bazli.json

Çalıştırma: .venv\\Scripts\\python.exe tools\\nesne_bazli_karsilastirma.py
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
oku = lambda ad: list(csv.DictReader(open(KOK / "ciktilar" / ad, encoding="utf-8")))
nesne = {r["dosya"]: r["nesne"] for r in oku("telefon_yeni_etiketleri.csv")}
tahmin = oku("telefon_yeni_tahminleri.csv")


def iki_yonlu(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


sonuc = {"fotograf": len(tahmin), "nesne": len(set(nesne.values()))}
for yeni, eski in (("v3", "v2"), ("v3", "eski")):
    d = [(nesne[r["dosya"]], r[f"{yeni}_tahmin"] == r["gercek"], r[f"{eski}_tahmin"] == r["gercek"]) for r in tahmin]
    f1, f2 = sum(a and not b for _, a, b in d), sum(b and not a for _, a, b in d)
    g = defaultdict(list)
    for n, a, b in d:
        g[n].append(a - b)
    fark = [sum(v) / len(v) for v in g.values()]
    n1, n2 = sum(x > 0 for x in fark), sum(x < 0 for x in fark)
    sonuc[f"{yeni}_{eski}"] = {"fotograf": {"yalniz_yeni_dogru": f1, "yalniz_eski_dogru": f2, "mcnemar_p": round(iki_yonlu(f1, f2), 4)},
                               "nesne": {"yeni_daha_iyi": n1, "eski_daha_iyi": n2, "esit": len(fark) - n1 - n2, "isaret_testi_p": round(iki_yonlu(n1, n2), 4)}}
(KOK / "ciktilar" / "telefon_yeni_nesne_bazli.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
