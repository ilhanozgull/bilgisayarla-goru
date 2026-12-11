// Uygulamanın renkleri ve ölçüleri. Yeşil ana renk, kutu renkleri sınıf dosyasında.

export const RENK = {
  arkaPlan: '#F3F6F1',
  yuzey: '#FFFFFF',
  cizgi: '#E1E8DE',
  ana: '#1F6F43',
  anaKoyu: '#155234',
  anaAcik: '#E3F1E7',
  metin: '#16231B',
  soluk: '#5A6B60',
  uyari: '#9A5B00',
  uyariArka: '#FFF4E0',
  uyariCizgi: '#F5D9A6',
  hata: '#B42318',
  hataArka: '#FEF0EE',
  dogru: '#1F7A3F',
  yanlis: '#B42318',
};

export const OLCU = {
  kenar: 20,
  koseBuyuk: 22,
  kose: 14,
  bosluk: 12,
};

export const yuzde = (p: number) => `%${Math.round(p * 100)}`;
