// Sınıflar, Türkçe adları ve Sıfır Atık kutu renkleri.
// Sıra labels.txt ile aynı olmalı (modelin çıktı sırası). Kaynak: sunucu/model/model_bilgisi.json

export type Sinif = {
  ad: string; // modelin etiketi (RealWaste)
  tr: string; // Türkçe adı
  kutu: string; // atılacağı kutu
  kutuRenk: string; // kutunun rengi (hex)
  ipucu: string; // kısa açıklama
};

export const SINIFLAR: Sinif[] = [
  { ad: 'Cardboard', tr: 'Karton', kutu: 'Mavi', kutuRenk: '#1E63B5', ipucu: 'Koli ve karton ambalajlar düzleştirilip mavi kutuya.' },
  { ad: 'Food Organics', tr: 'Yemek atığı', kutu: 'Kahverengi', kutuRenk: '#7A4E2D', ipucu: 'Yemek artıkları organik atık kutusuna.' },
  { ad: 'Glass', tr: 'Cam', kutu: 'Yeşil', kutuRenk: '#2E8B3E', ipucu: 'Şişe ve kavanozlar kapağı çıkarılıp yeşil kutuya.' },
  { ad: 'Metal', tr: 'Metal', kutu: 'Gri', kutuRenk: '#8A8F96', ipucu: 'Kutu, konserve ve teneke gri kutuya.' },
  { ad: 'Miscellaneous Trash', tr: 'Diğer çöp', kutu: 'Koyu gri', kutuRenk: '#3F444A', ipucu: 'Geri dönüşmeyen karışık atıklar çöp kutusuna.' },
  { ad: 'Paper', tr: 'Kağıt', kutu: 'Mavi', kutuRenk: '#1E63B5', ipucu: 'Gazete, dergi ve kağıtlar mavi kutuya.' },
  { ad: 'Plastic', tr: 'Plastik', kutu: 'Sarı', kutuRenk: '#E0B000', ipucu: 'Pet şişe ve plastik ambalajlar sarı kutuya.' },
  { ad: 'Textile Trash', tr: 'Tekstil', kutu: 'Pembe', kutuRenk: '#D65A93', ipucu: 'Kıyafet ve kumaşlar tekstil kutusuna.' },
  { ad: 'Vegetation', tr: 'Bitki', kutu: 'Kahverengi', kutuRenk: '#7A4E2D', ipucu: 'Yaprak, çim ve dallar organik atık kutusuna.' },
];

/** 04 defterinde seçilen eşik: tahminlerin %91'i üstünde kalıyor, onların doğruluğu %93. */
export const GUVEN_ESIGI = 0.6;

export const MODEL_BILGISI = {
  ad: 'ConvNeXtTiny + EfficientNetV2B0 topluluğu',
  dosya: 'model_float16.tflite (68 MB)',
  testDogruluk: 0.895,
  testMacroF1: 0.9,
  girdi: '224 × 224 RGB, 0-255 (normalizasyon modelin içinde)',
  testGoruntusu: 714,
};
