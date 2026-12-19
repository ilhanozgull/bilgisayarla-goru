"""Uygulamadaki modelin (v3) Grad-CAM haritalarını doğrudan TFLite dosyasından çizer.

Neden TensorFlow ve geri yayılım gerekmiyor: topluluğun iki ağı da "son öznitelik haritası F (7x7xK) -> ortalama (GAP) ->
yoğun katman W -> softmax" diye bitiyor. Softmax öncesi skor s_c = toplam_k W[c,k] * ort_ij F[i,j,k] + b_c olduğu için
Grad-CAM'in istediği gradyan ds_c/dF[i,j,k] = W[c,k] / 49, yani görüntüden bağımsız. Kanal ağırlığı bu değerdir ve
harita ReLU(toplam_k W[c,k] * F[:,:,k]) olur (ölçek dışında Grad-CAM ile birebir aynı). F ve W modelin içinden okunur.

Kontrol: olasılıklar F ve W'den yeniden hesaplanır; modelin kendi çıktısıyla ve uygulamadaki hızlı çalıştırmayla
(ciktilar/test_olasiliklari_v3.npz) karşılaştırılır.
Çıktı: ciktilar/sekiller/07_gradcam_v3.png, ciktilar/gradcam_v3.json

Çalıştırma: sunucu\\.venv\\Scripts\\python.exe tools\\v3_gradcam.py   (haritaları hesaplar)
            .venv\\Scripts\\python.exe tools\\v3_gradcam.py ciz      (şekli çizer; matplotlib burada)
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parent.parent
BILGI = json.loads((KOK / "web" / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
TR = [s["tr"] for s in BILGI["siniflar"]]
ARA = KOK / "data" / "gradcam_v3.npz"  # ara dosya, git'e girmez
KAC = 5


def hazirla(yol):
    r = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
    k = min(r.size)
    x, y = (r.width - k) // 2, (r.height - k) // 2
    return np.asarray(r.crop((x, y, x + k, y + k)).resize((224, 224), Image.BILINEAR, reducing_gap=None), np.uint8)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def hesapla():
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    d = np.load(KOK / "ciktilar" / "test_olasiliklari_v3.npz")
    dosya, y, P = d["dosya"], d["gercek"], d["olasilik"]
    t, guven = P.argmax(1), P.max(1)
    gizli = np.array(["Paper_56." in f for f in dosya])  # kişisel bilgi içeren görüntü
    rng = np.random.default_rng(42)
    dogrular = [int(rng.choice(np.flatnonzero((t == y) & (y == c) & ~gizli))) for c in rng.permutation(len(TR))[:KAC]]
    yanlislar = [int(i) for i in np.argsort(-guven) if t[i] != y[i] and not gizli[i]][:KAC]  # modelin en emin olduğu yanlışlar

    m = Interpreter(model_path=str(KOK / "web" / "model" / "model_float16.tflite"), num_threads=4, experimental_preserve_all_tensors=True,
                    experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    m.allocate_tensors()
    ad = {x["index"]: x["name"] for x in m.get_tensor_details()}
    ureten = {int(o): op for op in m._get_ops_details() for o in op["outputs"]}
    uyeler = {}
    for op in m._get_ops_details():
        if op["op_name"] == "SOFTMAX":
            fc = ureten[int(op["inputs"][0])]
            ort = ureten[int(fc["inputs"][0])]
            assert fc["op_name"] == "FULLY_CONNECTED" and ort["op_name"] == "MEAN"
            isim = next(u for u in ("ConvNeXtTiny", "EfficientNetV2B0") if u in ad[int(op["outputs"][0])])
            uyeler[isim] = [int(ort["inputs"][0]), int(fc["inputs"][1]), int(fc["inputs"][2])]
    assert set(uyeler) == {"ConvNeXtTiny", "EfficientNetV2B0"}, uyeler
    gi, ci = m.get_input_details()[0]["index"], m.get_output_details()[0]["index"]

    resim, harita, ornek, sapma1, sapma2 = [], [], [], [], []
    for i in dogrular + yanlislar:
        x = hazirla(KOK / "data" / "realwaste" / "RealWaste" / dosya[i])
        m.set_tensor(gi, x.astype(np.float32)[None])
        m.invoke()
        cikti, sinif = m.get_tensor(ci)[0].copy(), int(t[i])
        olasiliklar, haritalar = [], []
        for F_no, W_no, b_no in (uyeler["ConvNeXtTiny"], uyeler["EfficientNetV2B0"]):
            F, W, b = m.get_tensor(F_no)[0], m.get_tensor(W_no), m.get_tensor(b_no)
            olasiliklar.append(softmax(W @ F.mean((0, 1)) + b))
            h = np.maximum((F * W[sinif]).sum(-1), 0)  # modelin söylediği sınıf için
            haritalar.append(h / (h.max() + 1e-9))
        sapma1.append(float(np.abs(np.mean(olasiliklar, 0) - cikti).max()))
        sapma2.append(float(np.abs(cikti - P[i]).max()))
        resim.append(x)
        harita.append(haritalar)
        ornek.append({"dosya": str(dosya[i]), "gercek": TR[y[i]], "tahmin": TR[sinif], "guven": round(float(guven[i]), 3),
                      "uyelerin_tahmini": [TR[int(o.argmax())] for o in olasiliklar]})
    sonuc = {"model": "v3 (web/model/model_float16.tflite)", "yontem": "Grad-CAM, GAP + yoğun katman için kapalı biçim; topluluğun söylediği sınıf",
             "kontrol": {"F_ve_Wden_olasilik_ile_model_ciktisi_en_buyuk_fark": max(sapma1), "hizli_calistirma_ile_en_buyuk_fark": max(sapma2)},
             "ornekler": ornek}
    (KOK / "ciktilar" / "gradcam_v3.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(ARA, resim=np.array(resim), harita=np.array(harita))
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))


def ciz():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, ornek = np.load(ARA), json.loads((KOK / "ciktilar" / "gradcam_v3.json").read_text(encoding="utf-8"))["ornekler"]
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(3, 2 * KAC + 1, figsize=(15.6, 5.2), gridspec_kw={"width_ratios": [1] * KAC + [0.12] + [1] * KAC})
    for r in range(3):
        axes[r][KAC].axis("off")
    for j, o in enumerate(ornek):
        s, renk = j + (j >= KAC), "#1f6f43" if o["gercek"] == o["tahmin"] else "#b00020"
        for r in range(3):
            ax = axes[r][s]
            ax.imshow(d["resim"][j])
            if r:
                h = Image.fromarray((255 * d["harita"][j][r - 1]).astype(np.uint8)).resize((224, 224), Image.BILINEAR)
                ax.imshow(np.asarray(h), cmap="jet", alpha=0.45, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for k in ax.spines.values():
                k.set_color(renk)
                k.set_linewidth(1.6)
        axes[0][s].set_title(f"gerçek: {o['gercek']}\ntahmin: {o['tahmin']}", fontsize=10, color=renk)
    for r, ad in enumerate(("Görüntü", "ConvNeXtTiny", "EfficientNetV2B0")):
        axes[r][0].set_ylabel(ad, fontsize=10.5, fontweight="bold")
    fig.tight_layout(pad=0.4, w_pad=0.35, h_pad=0.35)
    fig.savefig(KOK / "ciktilar" / "sekiller" / "07_gradcam_v3.png", dpi=150)


ciz() if "ciz" in sys.argv else hesapla()
