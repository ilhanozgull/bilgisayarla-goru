// Bilgi ekranı: model bilgisi, kutu renkleri, nasıl çalışır, cihaz testi, veri seti.

import Ionicons from '@expo/vector-icons/Ionicons';
import { Asset } from 'expo-asset';
import { useState } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';

import { Baslik, Buton, Kart } from './bilesenler';
import { tahminEt } from './model';
import { MODEL_BILGISI, SINIFLAR } from './siniflar';
import type { ModelHali } from './TaraEkrani';
import { TEST_GORUNTULERI } from './testGoruntuleri';
import { OLCU, RENK } from './tema';

type TestSatiri = { ad: string; gercek: string; tahmin: string; dogru: boolean; ayni?: boolean; modelMs: number; hazirlamaMs: number };
type TestHali =
  | { durum: 'bos' }
  | { durum: 'calisiyor'; bitti: number }
  | { durum: 'bitti'; satirlar: TestSatiri[] }
  | { durum: 'hata'; mesaj: string };

const trAdi = (ad: string) => SINIFLAR.find((x) => x.ad === ad)?.tr ?? ad;
const ortanca = (d: number[]) => {
  const a = [...d].sort((x, y) => x - y);
  return a.length ? a[Math.floor(a.length / 2)] : 0;
};

export function BilgiEkrani({ modelHali }: { modelHali: ModelHali }) {
  const [test, setTest] = useState<TestHali>({ durum: 'bos' });

  const testiBaslat = async () => {
    setTest({ durum: 'calisiyor', bitti: 0 });
    const satirlar: TestSatiri[] = [];
    try {
      for (const g of TEST_GORUNTULERI) {
        const varlik = Asset.fromModule(g.kaynak);
        await varlik.downloadAsync();
        const t = await tahminEt(varlik.localUri ?? varlik.uri);
        const tahmin = SINIFLAR[t.sira[0]].ad;
        satirlar.push({
          ad: g.ad,
          gercek: g.sinif,
          tahmin,
          dogru: tahmin === g.sinif,
          ayni: g.beklenen ? tahmin === g.beklenen : undefined,
          modelMs: t.sureMs.model,
          hazirlamaMs: t.sureMs.hazirlama,
        });
        setTest({ durum: 'calisiyor', bitti: satirlar.length });
      }
      setTest({ durum: 'bitti', satirlar });
    } catch (hata) {
      setTest({ durum: 'hata', mesaj: hata instanceof Error ? hata.message : String(hata) });
    }
  };

  const kutular = Array.from(new Set(SINIFLAR.map((x) => x.kutu)));

  return (
    <ScrollView contentContainerStyle={s.icerik}>
      <Text style={s.baslik}>Bilgi</Text>

      <Kart>
        <Baslik ikon="hardware-chip" metin="Model" />
        <Satir ad="Mimari" deger={MODEL_BILGISI.ad} />
        <Satir ad="Test doğruluğu" deger={`%${(MODEL_BILGISI.testDogruluk * 100).toFixed(1).replace('.', ',')} (${MODEL_BILGISI.testGoruntusu} görüntü)`} />
        <Satir ad="Macro F1" deger={MODEL_BILGISI.testMacroF1.toFixed(3).replace('.', ',')} />
        <Satir ad="Girdi" deger={MODEL_BILGISI.girdi} />
        <Satir ad="Dosya" deger={MODEL_BILGISI.dosya} />
        <Satir ad="Çalıştığı yer" deger="Telefonun işlemcisi (TensorFlow Lite), internet gerekmez" />
        <Satir
          ad="Yükleme"
          deger={modelHali.durum === 'hazir' ? `${modelHali.sureMs} ms` : modelHali.durum === 'yukleniyor' ? 'yükleniyor…' : 'hata'}
        />
      </Kart>

      <Kart>
        <Baslik ikon="color-palette" metin="Kutu renkleri (Sıfır Atık)" />
        {kutular.map((kutu) => {
          const uyeler = SINIFLAR.filter((x) => x.kutu === kutu);
          return (
            <View key={kutu} style={s.kutuSatir}>
              <View style={[s.kutuRenk, { backgroundColor: uyeler[0].kutuRenk }]}>
                <Ionicons name="trash" size={16} color="#fff" />
              </View>
              <Text style={s.kutuAd}>{kutu}</Text>
              <Text style={s.kutuUyeler}>{uyeler.map((x) => x.tr).join(', ')}</Text>
            </View>
          );
        })}
      </Kart>

      <Kart>
        <Baslik ikon="git-network" metin="Nasıl çalışır" />
        <Adim no={1} metin="Fotoğraf kameradan ya da galeriden alınır, nesne kare çerçeveye kırpılır." />
        <Adim no={2} metin="Fotoğraf adım adım yarılanarak 224×224 piksele küçültülür (eğitimdeki gibi)." />
        <Adim no={3} metin="İki ağın (ConvNeXtTiny ve EfficientNetV2B0) ortalaması telefonda hesaplanır." />
        <Adim no={4} metin="En yüksek olasılık %60'ın üstündeyse sonuç gösterilir, değilse yeniden çekmeniz istenir." />
      </Kart>

      <Kart>
        <Baslik ikon="flask" metin="Cihaz testi" />
        <Text style={s.govde}>
          Uygulamaya gömülü {TEST_GORUNTULERI.length} test görüntüsü (her sınıftan 2, eğitimde hiç kullanılmadı) bu
          telefonda modelden geçirilir. Doğruluk ve süre ölçülür, sonuçlar bilgisayardaki sonuçla karşılaştırılır.
        </Text>
        <Buton
          metin={test.durum === 'calisiyor' ? `Çalışıyor ${test.bitti}/${TEST_GORUNTULERI.length}` : 'Testi başlat'}
          ikon="play"
          onPress={testiBaslat}
          pasif={modelHali.durum !== 'hazir' || test.durum === 'calisiyor'}
          yukleniyor={test.durum === 'calisiyor'}
        />
        {test.durum === 'hata' && <Text style={[s.govde, { color: RENK.hata }]}>Test yarıda kaldı: {test.mesaj}</Text>}
        {test.durum === 'bitti' && <TestSonucu satirlar={test.satirlar} />}
      </Kart>

      <Kart>
        <Baslik ikon="library" metin="Veri seti ve lisans" />
        <Text style={s.govde}>
          RealWaste veri seti (UCI Machine Learning Repository): 4.752 gerçek atık fotoğrafı, 9 sınıf. Lisans CC BY-NC-SA
          4.0. Bölme grup bazlı yapıldı: aynı nesnenin fotoğrafları hep aynı bölümde.
        </Text>
        <Text style={s.soluk}>Bilgisayarla Görü dersi projesi · Giresun Üniversitesi Bilgisayar Mühendisliği</Text>
      </Kart>
    </ScrollView>
  );
}

function TestSonucu({ satirlar }: { satirlar: TestSatiri[] }) {
  const dogru = satirlar.filter((x) => x.dogru).length;
  const karsilastirilan = satirlar.filter((x) => x.ayni !== undefined);
  const ayni = karsilastirilan.filter((x) => x.ayni).length;
  return (
    <View style={{ gap: 10 }}>
      <View style={s.ozet}>
        <Ozet deger={`${dogru}/${satirlar.length}`} ad="doğru" />
        <Ozet deger={`${ortanca(satirlar.map((x) => x.modelMs))} ms`} ad="model (ortanca)" />
        <Ozet deger={`${ortanca(satirlar.map((x) => x.hazirlamaMs))} ms`} ad="hazırlama" />
      </View>
      {karsilastirilan.length > 0 && (
        <Text style={s.govde}>
          Bilgisayardaki tahminle aynı: {ayni}/{karsilastirilan.length}
        </Text>
      )}
      {satirlar.map((x) => (
        <View key={x.ad} style={s.testSatir}>
          <Ionicons name={x.dogru ? 'checkmark-circle' : 'close-circle'} size={18} color={x.dogru ? RENK.dogru : RENK.yanlis} />
          <Text style={s.testAd} numberOfLines={1}>
            {trAdi(x.gercek)}
          </Text>
          <Text style={s.testTahmin} numberOfLines={1}>
            → {trAdi(x.tahmin)}
          </Text>
          <Text style={s.testMs}>{x.modelMs} ms</Text>
        </View>
      ))}
    </View>
  );
}

function Satir({ ad, deger }: { ad: string; deger: string }) {
  return (
    <View style={s.satir}>
      <Text style={s.satirAd}>{ad}</Text>
      <Text style={s.satirDeger}>{deger}</Text>
    </View>
  );
}

function Adim({ no, metin }: { no: number; metin: string }) {
  return (
    <View style={s.adim}>
      <View style={s.adimNo}>
        <Text style={s.adimNoMetin}>{no}</Text>
      </View>
      <Text style={s.adimMetin}>{metin}</Text>
    </View>
  );
}

function Ozet({ deger, ad }: { deger: string; ad: string }) {
  return (
    <View style={s.ozetKutu}>
      <Text style={s.ozetDeger}>{deger}</Text>
      <Text style={s.ozetAd}>{ad}</Text>
    </View>
  );
}

const s = StyleSheet.create({
  icerik: { padding: OLCU.kenar, gap: OLCU.bosluk + 4, paddingBottom: 32 },
  baslik: { fontSize: 30, fontWeight: '800', color: RENK.metin, letterSpacing: -0.5, marginTop: 4 },
  govde: { fontSize: 14, color: RENK.metin, lineHeight: 21 },
  soluk: { fontSize: 13, color: RENK.soluk, lineHeight: 18 },
  satir: { flexDirection: 'row', gap: 12, alignItems: 'flex-start' },
  satirAd: { width: 110, fontSize: 13, color: RENK.soluk, fontWeight: '600', lineHeight: 19 },
  satirDeger: { flex: 1, fontSize: 14, color: RENK.metin, fontWeight: '600', lineHeight: 19 },
  kutuSatir: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  kutuRenk: { width: 32, height: 32, borderRadius: 10, alignItems: 'center', justifyContent: 'center' },
  kutuAd: { width: 84, fontSize: 14, fontWeight: '700', color: RENK.metin },
  kutuUyeler: { flex: 1, fontSize: 14, color: RENK.soluk },
  adim: { flexDirection: 'row', gap: 12, alignItems: 'flex-start' },
  adimNo: {
    width: 26,
    height: 26,
    borderRadius: 13,
    backgroundColor: RENK.anaAcik,
    alignItems: 'center',
    justifyContent: 'center',
  },
  adimNoMetin: { color: RENK.ana, fontWeight: '800' },
  adimMetin: { flex: 1, fontSize: 14, color: RENK.metin, lineHeight: 20 },
  ozet: { flexDirection: 'row', gap: 10 },
  ozetKutu: { flex: 1, backgroundColor: RENK.anaAcik, borderRadius: OLCU.kose, paddingVertical: 12, alignItems: 'center' },
  ozetDeger: { fontSize: 18, fontWeight: '800', color: RENK.anaKoyu },
  ozetAd: { fontSize: 12, color: RENK.soluk, marginTop: 2 },
  testSatir: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  testAd: { width: 92, fontSize: 13, color: RENK.metin, fontWeight: '600' },
  testTahmin: { flex: 1, fontSize: 13, color: RENK.soluk },
  testMs: { fontSize: 12, color: RENK.soluk, width: 60, textAlign: 'right' },
});
