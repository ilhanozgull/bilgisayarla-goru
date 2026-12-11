// Ana ekran: fotoğraf çek ya da galeriden seç, model telefonda çalışsın, sonucu göster.

import Ionicons from '@expo/vector-icons/Ionicons';
import * as ImagePicker from 'expo-image-picker';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, Image, Linking, ScrollView, StyleSheet, Text, View, type ScrollViewInstance } from 'react-native';

import { Baslik, Buton, GuvenCubugu, Kart, KucukCubuk, KutuRozeti } from './bilesenler';
import { tahminEt, type Tahmin } from './model';
import { GUVEN_ESIGI, SINIFLAR } from './siniflar';
import { OLCU, RENK, yuzde } from './tema';

export type ModelHali = { durum: 'yukleniyor' } | { durum: 'hazir'; sureMs: number } | { durum: 'hata'; mesaj: string };

type Islem =
  | { durum: 'bos' }
  | { durum: 'calisiyor'; uri: string }
  | { durum: 'bitti'; uri: string; tahmin: Tahmin }
  | { durum: 'hata'; uri?: string; mesaj: string };

const SECIM: ImagePicker.ImagePickerOptions = {
  mediaTypes: 'images',
  allowsEditing: true, // kullanıcı nesneyi kare çerçeveye sığdırır (eğitim görüntüleri gibi)
  aspect: [1, 1],
  quality: 1,
};

export function TaraEkrani({ modelHali, modeliTekrarYukle }: { modelHali: ModelHali; modeliTekrarYukle: () => void }) {
  const [islem, setIslem] = useState<Islem>({ durum: 'bos' });
  const kaydirma = useRef<ScrollViewInstance>(null);
  const hazir = modelHali.durum === 'hazir';
  const mesgul = islem.durum === 'calisiyor';

  const isle = useCallback(async (uri: string) => {
    setIslem({ durum: 'calisiyor', uri });
    try {
      const tahmin = await tahminEt(uri);
      setIslem({ durum: 'bitti', uri, tahmin });
      kaydirma.current?.scrollTo({ y: 0, animated: true });
    } catch (hata) {
      setIslem({ durum: 'hata', uri, mesaj: hataMetni(hata) });
    }
  }, []);

  // Android bazen kamera açıkken uygulamayı kapatır; dönüşte seçilen fotoğrafı kurtar.
  useEffect(() => {
    ImagePicker.getPendingResultAsync()
      .then((sonuc) => {
        if (sonuc && 'canceled' in sonuc && !sonuc.canceled && sonuc.assets?.[0]) {
          isle(sonuc.assets[0].uri);
        }
      })
      .catch(() => {});
  }, [isle]);

  const kameraAc = async () => {
    try {
      const izin = await ImagePicker.requestCameraPermissionsAsync();
      if (!izin.granted) {
        izinUyarisi(izin.canAskAgain);
        return;
      }
      const sonuc = await ImagePicker.launchCameraAsync(SECIM);
      if (!sonuc.canceled && sonuc.assets[0]) {
        await isle(sonuc.assets[0].uri);
      }
    } catch (hata) {
      setIslem({ durum: 'hata', mesaj: `Kamera açılamadı: ${hataMetni(hata)}` });
    }
  };

  const galeriAc = async () => {
    try {
      const sonuc = await ImagePicker.launchImageLibraryAsync(SECIM);
      if (!sonuc.canceled && sonuc.assets[0]) {
        await isle(sonuc.assets[0].uri);
      }
    } catch (hata) {
      setIslem({ durum: 'hata', mesaj: `Galeri açılamadı: ${hataMetni(hata)}` });
    }
  };

  return (
    <View style={s.kok}>
      <ScrollView ref={kaydirma} contentContainerStyle={s.icerik}>
        <View style={s.ust}>
          <Text style={s.baslik}>Atık Ayrıştırma</Text>
          <Text style={s.altBaslik}>Atığın fotoğrafını çek, hangi kutuya atılacağını öğren.</Text>
          <ModelRozeti hali={modelHali} />
        </View>

        {modelHali.durum === 'hata' && (
          <Kart stil={{ backgroundColor: RENK.hataArka, borderColor: '#F7C8C2' }}>
            <Baslik ikon="alert-circle" metin="Model yüklenemedi" />
            <Text style={s.govde}>{modelHali.mesaj}</Text>
            <Buton metin="Tekrar dene" ikon="refresh" tur="ikincil" onPress={modeliTekrarYukle} />
          </Kart>
        )}

        {islem.durum === 'bos' && <BosDurum />}
        {islem.durum === 'calisiyor' && <Calisiyor uri={islem.uri} />}
        {islem.durum === 'bitti' && <Sonuc uri={islem.uri} tahmin={islem.tahmin} tekrar={kameraAc} />}
        {islem.durum === 'hata' && (
          <Kart stil={{ backgroundColor: RENK.hataArka, borderColor: '#F7C8C2' }}>
            <Baslik ikon="close-circle" metin="Fotoğraf işlenemedi" />
            <Text style={s.govde}>{islem.mesaj}</Text>
            <Text style={s.soluk}>Başka bir fotoğrafla tekrar deneyin.</Text>
          </Kart>
        )}
      </ScrollView>

      <View style={s.altCubuk}>
        <Buton metin="Fotoğraf çek" ikon="camera" onPress={kameraAc} pasif={!hazir || mesgul} yukleniyor={mesgul} />
        <Buton metin="Galeriden seç" ikon="images" tur="ikincil" onPress={galeriAc} pasif={!hazir || mesgul} />
      </View>
    </View>
  );
}

function ModelRozeti({ hali }: { hali: ModelHali }) {
  if (hali.durum === 'yukleniyor') {
    return (
      <View style={[s.modelRozet, { backgroundColor: '#ECEFEA' }]}>
        <ActivityIndicator size="small" color={RENK.soluk} />
        <Text style={[s.modelRozetMetin, { color: RENK.soluk }]}>Model yükleniyor (68 MB)…</Text>
      </View>
    );
  }
  if (hali.durum === 'hata') {
    return (
      <View style={[s.modelRozet, { backgroundColor: RENK.hataArka }]}>
        <Ionicons name="alert-circle" size={16} color={RENK.hata} />
        <Text style={[s.modelRozetMetin, { color: RENK.hata }]}>Model yüklenemedi</Text>
      </View>
    );
  }
  return (
    <View style={[s.modelRozet, { backgroundColor: RENK.anaAcik }]}>
      <Ionicons name="cloud-offline" size={16} color={RENK.ana} />
      <Text style={[s.modelRozetMetin, { color: RENK.ana }]}>Model telefonda · internet gerekmez</Text>
    </View>
  );
}

function BosDurum() {
  return (
    <Kart>
      <View style={s.bosIkon}>
        <Ionicons name="leaf" size={40} color={RENK.ana} />
      </View>
      <Text style={s.bosBaslik}>Başlamak için bir fotoğraf çekin</Text>
      <Text style={s.govde}>
        Model 9 atık türünü tanır: karton, kağıt, plastik, cam, metal, yemek atığı, bitki, tekstil ve diğer çöp.
      </Text>
      <View style={s.ipuclari}>
        <Ipucu metin="Nesneyi tek başına ve yakından çekin." />
        <Ipucu metin="Açılan kırpma ekranında nesneyi kareye sığdırın." />
        <Ipucu metin="İyi ışıkta, sade bir zeminde çekin." />
      </View>
    </Kart>
  );
}

function Ipucu({ metin }: { metin: string }) {
  return (
    <View style={s.ipucu}>
      <Ionicons name="checkmark-circle" size={18} color={RENK.ana} />
      <Text style={s.ipucuMetin}>{metin}</Text>
    </View>
  );
}

function Calisiyor({ uri }: { uri: string }) {
  return (
    <Kart>
      <Image source={{ uri }} style={s.foto} />
      <View style={s.calisiyor}>
        <ActivityIndicator color={RENK.ana} />
        <Text style={s.govde}>Model telefonda çalışıyor…</Text>
      </View>
    </Kart>
  );
}

function Sonuc({ uri, tahmin, tekrar }: { uri: string; tahmin: Tahmin; tekrar: () => void }) {
  const ilk = tahmin.sira[0];
  const p = tahmin.olasiliklar[ilk];
  const sinif = SINIFLAR[ilk];
  const emin = p >= GUVEN_ESIGI;

  return (
    <View style={{ gap: OLCU.bosluk }}>
      <Kart>
        <Image source={{ uri }} style={s.foto} />
        {emin ? (
          <>
            <Text style={s.etiket}>Tahmin</Text>
            <Text style={s.sinifAdi}>{sinif.tr}</Text>
            <KutuRozeti kutu={sinif.kutu} renk={sinif.kutuRenk} />
            <Text style={s.govde}>{sinif.ipucu}</Text>
          </>
        ) : (
          <View style={s.uyari}>
            <View style={s.uyariBaslik}>
              <Ionicons name="help-circle" size={22} color={RENK.uyari} />
              <Text style={s.uyariBaslikMetin}>Emin değilim</Text>
            </View>
            <Text style={s.uyariMetin}>
              En yakın tahmin {sinif.tr} ({yuzde(p)}), ama güven %{GUVEN_ESIGI * 100} eşiğinin altında. Nesneyi tek
              başına, yakından ve iyi ışıkta tekrar çekin.
            </Text>
            <Buton metin="Tekrar çek" ikon="camera-reverse" tur="ikincil" onPress={tekrar} />
          </View>
        )}
        <GuvenCubugu p={p} renk={emin ? sinif.kutuRenk : RENK.uyari} />
      </Kart>

      <Kart>
        <Baslik ikon="podium" metin="Diğer olasılıklar" />
        {tahmin.sira.slice(0, 3).map((i) => (
          <View key={i} style={s.olasilikSatir}>
            <View style={[s.nokta, { backgroundColor: SINIFLAR[i].kutuRenk }]} />
            <Text style={s.olasilikAd}>{SINIFLAR[i].tr}</Text>
            <KucukCubuk p={tahmin.olasiliklar[i]} renk={SINIFLAR[i].kutuRenk} />
            <Text style={s.olasilikDeger}>{yuzde(tahmin.olasiliklar[i])}</Text>
          </View>
        ))}
        <View style={s.sure}>
          <Ionicons name="speedometer-outline" size={16} color={RENK.soluk} />
          <Text style={s.soluk}>
            Hazırlama {tahmin.sureMs.hazirlama} ms · Model {tahmin.sureMs.model} ms · telefonda, internetsiz
          </Text>
        </View>
      </Kart>
    </View>
  );
}

function izinUyarisi(tekrarSorulabilir: boolean) {
  if (tekrarSorulabilir) {
    Alert.alert('Kamera izni gerekli', 'Atığın fotoğrafını çekebilmek için kamera izni verin.');
  } else {
    Alert.alert('Kamera izni kapalı', 'Kamera iznini telefonun ayarlarından açabilirsiniz.', [
      { text: 'Vazgeç', style: 'cancel' },
      { text: 'Ayarları aç', onPress: () => Linking.openSettings() },
    ]);
  }
}

function hataMetni(hata: unknown): string {
  if (hata instanceof Error) return hata.message;
  return String(hata);
}

const s = StyleSheet.create({
  kok: { flex: 1 },
  icerik: { padding: OLCU.kenar, gap: OLCU.bosluk + 4, paddingBottom: 32 },
  ust: { gap: 6, marginTop: 4, marginBottom: 4 },
  baslik: { fontSize: 30, fontWeight: '800', color: RENK.metin, letterSpacing: -0.5 },
  altBaslik: { fontSize: 15, color: RENK.soluk, lineHeight: 21 },
  modelRozet: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    gap: 6,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 7,
    marginTop: 6,
  },
  modelRozetMetin: { fontSize: 13, fontWeight: '700' },
  govde: { fontSize: 15, color: RENK.metin, lineHeight: 22 },
  soluk: { fontSize: 13, color: RENK.soluk, lineHeight: 18, flexShrink: 1 },
  bosIkon: {
    width: 72,
    height: 72,
    borderRadius: 36,
    backgroundColor: RENK.anaAcik,
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'center',
    marginTop: 4,
  },
  bosBaslik: { fontSize: 19, fontWeight: '800', color: RENK.metin, textAlign: 'center' },
  ipuclari: { gap: 10, marginTop: 4 },
  ipucu: { flexDirection: 'row', gap: 10, alignItems: 'flex-start' },
  ipucuMetin: { fontSize: 14, color: RENK.metin, flex: 1, lineHeight: 20 },
  foto: { width: '100%', aspectRatio: 1, borderRadius: OLCU.kose, backgroundColor: '#E7ECE5' },
  calisiyor: { flexDirection: 'row', alignItems: 'center', gap: 10, justifyContent: 'center', paddingVertical: 6 },
  etiket: { fontSize: 12, fontWeight: '700', color: RENK.soluk, letterSpacing: 1, textTransform: 'uppercase' },
  sinifAdi: { fontSize: 34, fontWeight: '800', color: RENK.metin, letterSpacing: -0.5, marginTop: -6 },
  uyari: {
    backgroundColor: RENK.uyariArka,
    borderColor: RENK.uyariCizgi,
    borderWidth: 1,
    borderRadius: OLCU.kose,
    padding: 14,
    gap: 10,
  },
  uyariBaslik: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  uyariBaslikMetin: { fontSize: 18, fontWeight: '800', color: RENK.uyari },
  uyariMetin: { fontSize: 14, color: RENK.metin, lineHeight: 20 },
  olasilikSatir: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  nokta: { width: 10, height: 10, borderRadius: 5 },
  olasilikAd: { width: 96, fontSize: 14, fontWeight: '600', color: RENK.metin },
  olasilikDeger: { width: 44, textAlign: 'right', fontSize: 14, fontWeight: '700', color: RENK.metin },
  sure: { flexDirection: 'row', alignItems: 'center', gap: 6, marginTop: 4 },
  altCubuk: {
    flexDirection: 'row',
    gap: 12,
    paddingHorizontal: OLCU.kenar,
    paddingVertical: 12,
    backgroundColor: RENK.arkaPlan,
    borderTopWidth: 1,
    borderTopColor: RENK.cizgi,
  },
});
