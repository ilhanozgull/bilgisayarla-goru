import Ionicons from '@expo/vector-icons/Ionicons';
import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import { BilgiEkrani } from './src/BilgiEkrani';
import { modeliYukle } from './src/model';
import { TaraEkrani, type ModelHali } from './src/TaraEkrani';
import { RENK } from './src/tema';

type Sekme = 'tara' | 'bilgi';

export default function App() {
  const [sekme, setSekme] = useState<Sekme>('tara');
  const [modelHali, setModelHali] = useState<ModelHali>({ durum: 'yukleniyor' });

  const yukle = useCallback(() => {
    setModelHali({ durum: 'yukleniyor' });
    modeliYukle()
      .then((d) => setModelHali({ durum: 'hazir', sureMs: d.sureMs }))
      .catch((hata) => setModelHali({ durum: 'hata', mesaj: hata instanceof Error ? hata.message : String(hata) }));
  }, []);

  useEffect(yukle, [yukle]);

  return (
    <SafeAreaProvider>
      <SafeAreaView style={s.kok} edges={['top', 'left', 'right', 'bottom']}>
        <StatusBar style="dark" />
        <View style={s.ekran}>
          {/* İki ekran da bellekte kalır; sekme değişince sonuç kaybolmaz. */}
          <View style={[s.ekran, sekme !== 'tara' && s.gizli]}>
            <TaraEkrani modelHali={modelHali} modeliTekrarYukle={yukle} />
          </View>
          <View style={[s.ekran, sekme !== 'bilgi' && s.gizli]}>
            <BilgiEkrani modelHali={modelHali} />
          </View>
        </View>
        <View style={s.sekmeler}>
          <SekmeButonu ad="Tara" ikon="scan" secili={sekme === 'tara'} onPress={() => setSekme('tara')} />
          <SekmeButonu ad="Bilgi" ikon="information-circle" secili={sekme === 'bilgi'} onPress={() => setSekme('bilgi')} />
        </View>
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

function SekmeButonu({
  ad,
  ikon,
  secili,
  onPress,
}: {
  ad: string;
  ikon: 'scan' | 'information-circle';
  secili: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="tab"
      accessibilityState={{ selected: secili }}
      accessibilityLabel={ad}
      onPress={onPress}
      style={s.sekme}
    >
      <Ionicons name={secili ? ikon : (`${ikon}-outline` as const)} size={24} color={secili ? RENK.ana : RENK.soluk} />
      <Text style={[s.sekmeAd, { color: secili ? RENK.ana : RENK.soluk }]}>{ad}</Text>
    </Pressable>
  );
}

const s = StyleSheet.create({
  kok: { flex: 1, backgroundColor: RENK.arkaPlan },
  ekran: { flex: 1 },
  gizli: { display: 'none' },
  sekmeler: {
    flexDirection: 'row',
    borderTopWidth: 1,
    borderTopColor: RENK.cizgi,
    backgroundColor: RENK.yuzey,
    paddingTop: 6,
    paddingBottom: 4,
  },
  sekme: { flex: 1, alignItems: 'center', gap: 2, paddingVertical: 4 },
  sekmeAd: { fontSize: 12, fontWeight: '700' },
});
