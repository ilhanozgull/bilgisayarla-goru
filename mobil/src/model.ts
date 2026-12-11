// Model telefonun içinde çalışır (TFLite, internet gerekmez).
//
// Ön işleme, modelin eğitimdeki girdisiyle aynı olacak şekilde yapılır:
//   1) Fotoğraf ortadan kare kırpılır (eğitim görüntüleri kareydi).
//   2) 224x224'e küçültülür. Android'in küçültme aracı antialias uygulamadığı için
//      resim önce 2'şer 2'şer yarılanır (her yarılama 2x2 ortalaması alır), sonra 224'e iner.
//      Bu yöntem bilgisayarda 714 test görüntüsüyle sınandı (tools/kucultme_testi.py).
//   3) Pikseller 0-255 aralığında float32 olarak verilir; normalizasyon modelin içinde.

import { Asset } from 'expo-asset';
import { File } from 'expo-file-system';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import { decode } from 'fast-png';
import { loadTensorflowModel, type TfliteModel } from 'react-native-fast-tflite';

import { SINIFLAR } from './siniflar';

export const GORUNTU = 224;
/** Çok büyük fotoğraflar belleğe bu boyuta indirilerek açılır (bellek taşmasını önler). */
const MAKS_KENAR = 2048;

let model: TfliteModel | null = null;
let yuklemeSozu: Promise<ModelDurumu> | null = null;

export type ModelDurumu = { sureMs: number; delegeler: string[] };

export type Tahmin = {
  olasiliklar: number[]; // SINIFLAR sırasıyla
  sira: number[]; // olasılığa göre büyükten küçüğe sınıf indeksleri
  sureMs: { hazirlama: number; model: number };
};

/** Modeli bir kez yükler; tekrar çağrılırsa aynı sözü döndürür. */
export function modeliYukle(): Promise<ModelDurumu> {
  if (!yuklemeSozu) {
    yuklemeSozu = (async () => {
      const t0 = Date.now();
      // Android'in yayın (release) derlemesinde model APK'nın kaynaklarında durur;
      // expo-asset onu önbelleğe dosya olarak kopyalar ve file:// adresi verir.
      const varlik = Asset.fromModule(require('../assets/model/model_float16.tflite'));
      await varlik.downloadAsync();
      const adres = varlik.localUri ?? varlik.uri;
      model = await loadTensorflowModel({ url: adres }, []);
      const giris = model.inputs[0];
      if (giris.dataType !== 'float32' || giris.shape.join('x') !== `1x${GORUNTU}x${GORUNTU}x3`) {
        throw new Error(`Beklenmeyen model girdisi: ${giris.dataType} ${giris.shape.join('x')}`);
      }
      return { sureMs: Date.now() - t0, delegeler: [...model.delegates] };
    })().catch((hata) => {
      yuklemeSozu = null; // bir sonraki denemede yeniden yüklensin
      throw hata;
    });
  }
  return yuklemeSozu;
}

/** Kenar 448 ve üstündeyse yarıya indir, en sonda 224'e in. Örnek: 3024 -> 1512, 756, 378, 224 */
export function yarilamaZinciri(kenar: number): number[] {
  const boyutlar: number[] = [];
  let k = kenar;
  while (k >= 2 * GORUNTU) {
    k = Math.round(k / 2);
    boyutlar.push(k);
  }
  boyutlar.push(GORUNTU);
  return boyutlar;
}

/** Fotoğrafı modelin girdisine (1x224x224x3, float32, 0-255) çevirir. */
export async function goruntuyuHazirla(uri: string): Promise<Float32Array> {
  const acilis = ImageManipulator.manipulate(uri, { maxWidth: MAKS_KENAR, maxHeight: MAKS_KENAR });
  const ilk = await acilis.renderAsync();
  const kenar = Math.min(ilk.width, ilk.height);
  if (kenar < 16) {
    throw new Error('Fotoğraf çok küçük.');
  }

  const islem = ImageManipulator.manipulate(ilk);
  islem.crop({
    originX: Math.floor((ilk.width - kenar) / 2),
    originY: Math.floor((ilk.height - kenar) / 2),
    width: kenar,
    height: kenar,
  });
  for (const k of yarilamaZinciri(kenar)) {
    islem.resize({ width: k, height: k });
  }
  const son = await islem.renderAsync();
  const kayit = await son.saveAsync({ format: SaveFormat.PNG }); // PNG: kayıpsız
  const dosya = new File(kayit.uri);

  try {
    const png = decode(await dosya.bytes());
    if (png.width !== GORUNTU || png.height !== GORUNTU || png.depth !== 8) {
      throw new Error(`Beklenmeyen görüntü: ${png.width}x${png.height}, ${png.depth} bit`);
    }
    const kanal = png.channels; // Android genelde 4 (RGBA) verir
    const girdi = new Float32Array(GORUNTU * GORUNTU * 3);
    for (let i = 0, j = 0; i < GORUNTU * GORUNTU; i++, j += kanal) {
      girdi[i * 3] = png.data[j];
      girdi[i * 3 + 1] = png.data[j + 1];
      girdi[i * 3 + 2] = png.data[j + 2];
    }
    return girdi;
  } finally {
    try {
      dosya.delete();
    } catch {
      // önbellekteki geçici dosya silinemezse sorun değil
    }
    acilis.release();
    ilk.release();
    islem.release();
    son.release();
  }
}

/** Fotoğrafı sınıflandırır. Model yüklü değilse önce yükler. */
export async function tahminEt(uri: string): Promise<Tahmin> {
  await modeliYukle();
  if (!model) {
    throw new Error('Model yüklenemedi.');
  }
  const t0 = Date.now();
  const girdi = await goruntuyuHazirla(uri);
  const t1 = Date.now();
  const ciktilar = await model.run([girdi.buffer as ArrayBuffer]);
  const t2 = Date.now();

  const p = Array.from(new Float32Array(ciktilar[0]));
  if (p.length !== SINIFLAR.length) {
    throw new Error(`Model ${p.length} sınıf döndürdü, ${SINIFLAR.length} bekleniyordu.`);
  }
  const sira = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
  return { olasiliklar: p, sira, sureMs: { hazirlama: t1 - t0, model: t2 - t1 } };
}
