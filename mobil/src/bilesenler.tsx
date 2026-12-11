// Ortak küçük bileşenler: kart, buton, güven çubuğu, kutu rozeti.

import Ionicons from '@expo/vector-icons/Ionicons';
import type { ComponentProps, ReactNode } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View, type ViewStyle } from 'react-native';

import { GUVEN_ESIGI } from './siniflar';
import { OLCU, RENK, yuzde } from './tema';

type IkonAdi = ComponentProps<typeof Ionicons>['name'];

export function Kart({ children, stil }: { children: ReactNode; stil?: ViewStyle }) {
  return <View style={[s.kart, stil]}>{children}</View>;
}

export function Baslik({ ikon, metin }: { ikon: IkonAdi; metin: string }) {
  return (
    <View style={s.baslik}>
      <Ionicons name={ikon} size={18} color={RENK.ana} />
      <Text style={s.baslikMetin}>{metin}</Text>
    </View>
  );
}

export function Buton({
  metin,
  ikon,
  onPress,
  tur = 'ana',
  pasif = false,
  yukleniyor = false,
}: {
  metin: string;
  ikon: IkonAdi;
  onPress: () => void;
  tur?: 'ana' | 'ikincil';
  pasif?: boolean;
  yukleniyor?: boolean;
}) {
  const ana = tur === 'ana';
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={metin}
      accessibilityState={{ disabled: pasif }}
      disabled={pasif}
      onPress={onPress}
      style={({ pressed }) => [
        s.buton,
        ana ? s.butonAna : s.butonIkincil,
        pasif && s.butonPasif,
        pressed && !pasif && { opacity: 0.85, transform: [{ scale: 0.98 }] },
      ]}
    >
      {yukleniyor ? (
        <ActivityIndicator color={ana ? '#fff' : RENK.ana} />
      ) : (
        <Ionicons name={ikon} size={22} color={ana ? '#fff' : RENK.ana} />
      )}
      <Text style={[s.butonMetin, { color: ana ? '#fff' : RENK.ana }]}>{metin}</Text>
    </Pressable>
  );
}

export function KutuRozeti({ kutu, renk }: { kutu: string; renk: string }) {
  return (
    <View style={[s.rozet, { backgroundColor: renk }]}>
      <Ionicons name="trash" size={14} color="#fff" />
      <Text style={s.rozetMetin}>{kutu} kutu</Text>
    </View>
  );
}

/** Güven çubuğu: dolu kısım olasılık, ince çizgi 0,6 eşiği. */
export function GuvenCubugu({ p, renk }: { p: number; renk: string }) {
  return (
    <View>
      <View style={s.cubukSatir}>
        <Text style={s.cubukEtiket}>Güven</Text>
        <Text style={[s.cubukDeger, { color: renk }]}>{yuzde(p)}</Text>
      </View>
      <View style={s.cubukZemin}>
        <View style={[s.cubukDolu, { width: `${Math.max(2, p * 100)}%`, backgroundColor: renk }]} />
        <View style={[s.esik, { left: `${GUVEN_ESIGI * 100}%` }]} />
      </View>
      <Text style={s.esikNot}>Çizgi: %{GUVEN_ESIGI * 100} eşiği. Altında kalırsa uygulama yeniden çekmenizi ister.</Text>
    </View>
  );
}

export function KucukCubuk({ p, renk }: { p: number; renk: string }) {
  return (
    <View style={s.kucukZemin}>
      <View style={[s.kucukDolu, { width: `${Math.max(1, p * 100)}%`, backgroundColor: renk }]} />
    </View>
  );
}

const s = StyleSheet.create({
  kart: {
    backgroundColor: RENK.yuzey,
    borderRadius: OLCU.koseBuyuk,
    borderWidth: 1,
    borderColor: RENK.cizgi,
    padding: 18,
    gap: OLCU.bosluk,
    shadowColor: '#0B2A17',
    shadowOpacity: 0.06,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 4 },
    elevation: 2,
  },
  baslik: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  baslikMetin: { fontSize: 15, fontWeight: '700', color: RENK.metin, letterSpacing: 0.2 },
  buton: {
    flex: 1,
    minHeight: 56,
    borderRadius: OLCU.kose + 2,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
    paddingHorizontal: 14,
  },
  butonAna: { backgroundColor: RENK.ana },
  butonIkincil: { backgroundColor: RENK.yuzey, borderWidth: 1.5, borderColor: RENK.ana },
  butonPasif: { opacity: 0.45 },
  butonMetin: { fontSize: 16, fontWeight: '700' },
  rozet: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    gap: 6,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  rozetMetin: { color: '#fff', fontWeight: '700', fontSize: 14 },
  cubukSatir: { flexDirection: 'row', justifyContent: 'space-between', marginBottom: 6 },
  cubukEtiket: { color: RENK.soluk, fontSize: 13, fontWeight: '600' },
  cubukDeger: { fontSize: 15, fontWeight: '800' },
  cubukZemin: { height: 12, borderRadius: 6, backgroundColor: '#E7ECE5', overflow: 'visible' },
  cubukDolu: { height: 12, borderRadius: 6 },
  esik: { position: 'absolute', top: -4, width: 2, height: 20, backgroundColor: RENK.metin, opacity: 0.55 },
  esikNot: { marginTop: 8, fontSize: 12, color: RENK.soluk, lineHeight: 16 },
  kucukZemin: { height: 6, borderRadius: 3, backgroundColor: '#E7ECE5', flex: 1 },
  kucukDolu: { height: 6, borderRadius: 3 },
});
