// Bilgi ekranı: model bilgisi, kutu renkleri, nasıl çalışır, veri seti.

import Ionicons from '@expo/vector-icons/Ionicons';
import { ScrollView, StyleSheet, Text, View } from 'react-native';

import { Baslik, Kart } from './bilesenler';
import { MODEL_BILGISI, SINIFLAR } from './siniflar';
import type { ModelHali } from './TaraEkrani';
import { OLCU, RENK } from './tema';

export function BilgiEkrani({ modelHali }: { modelHali: ModelHali }) {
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
        <Baslik ikon="library" metin="Veri seti ve lisans" />
        <Text style={s.govde}>
          Ana veri seti RealWaste (UCI Machine Learning Repository): 4.752 gerçek atık fotoğrafı, 9 sınıf. Lisans CC BY-NC-SA
          4.0. Bölme grup bazlı yapıldı: aynı nesnenin fotoğrafları hep aynı bölümde. Test doğruluğu RealWaste'in test
          bölümündedir.
        </Text>
        <Text style={s.govde}>
          Ev ortamındaki fotoğraflarda daha iyi çalışması için eğitime ek veri katıldı: Garbage Dataset ve Recyclable and
          Household Waste (Kaggle, MIT), TACO (CC BY 4.0) ve telefonla çekilen fotoğraflar.
        </Text>
        <Text style={s.soluk}>Bilgisayarla Görü dersi projesi · Giresun Üniversitesi Bilgisayar Mühendisliği</Text>
      </Kart>
    </ScrollView>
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
});
