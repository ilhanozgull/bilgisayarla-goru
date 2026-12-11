// Cihaz testi için uygulamaya gömülü 18 test görüntüsü (her sınıftan 2, test bölümünden, tohum 42).
// Bu görüntüler eğitimde hiç kullanılmadı. Kaynak: RealWaste (CC BY-NC-SA 4.0).

// beklenen: aynı ön işlemenin bilgisayardaki taklidiyle modelin verdiği tahmin (tools/kucultme_testi.py).
export type TestGoruntusu = { ad: string; sinif: string; kaynak: number; beklenen?: string };

export const TEST_GORUNTULERI: TestGoruntusu[] = [
  { ad: 'cardboard_83.jpg', sinif: 'Cardboard', beklenen: 'Cardboard', kaynak: require('../assets/test/cardboard_83.jpg') },
  { ad: 'cardboard_29.jpg', sinif: 'Cardboard', beklenen: 'Miscellaneous Trash', kaynak: require('../assets/test/cardboard_29.jpg') },
  { ad: 'food_organics_307.jpg', sinif: 'Food Organics', beklenen: 'Food Organics', kaynak: require('../assets/test/food_organics_307.jpg') },
  { ad: 'food_organics_141.jpg', sinif: 'Food Organics', beklenen: 'Food Organics', kaynak: require('../assets/test/food_organics_141.jpg') },
  { ad: 'glass_129.jpg', sinif: 'Glass', beklenen: 'Glass', kaynak: require('../assets/test/glass_129.jpg') },
  { ad: 'glass_115.jpg', sinif: 'Glass', beklenen: 'Glass', kaynak: require('../assets/test/glass_115.jpg') },
  { ad: 'metal_136.jpg', sinif: 'Metal', beklenen: 'Metal', kaynak: require('../assets/test/metal_136.jpg') },
  { ad: 'metal_642.jpg', sinif: 'Metal', beklenen: 'Metal', kaynak: require('../assets/test/metal_642.jpg') },
  { ad: 'miscellaneous_trash_120.jpg', sinif: 'Miscellaneous Trash', beklenen: 'Miscellaneous Trash', kaynak: require('../assets/test/miscellaneous_trash_120.jpg') },
  { ad: 'miscellaneous_trash_455.jpg', sinif: 'Miscellaneous Trash', beklenen: 'Miscellaneous Trash', kaynak: require('../assets/test/miscellaneous_trash_455.jpg') },
  { ad: 'paper_89.jpg', sinif: 'Paper', beklenen: 'Paper', kaynak: require('../assets/test/paper_89.jpg') },
  { ad: 'paper_373.jpg', sinif: 'Paper', beklenen: 'Paper', kaynak: require('../assets/test/paper_373.jpg') },
  { ad: 'plastic_40.jpg', sinif: 'Plastic', beklenen: 'Plastic', kaynak: require('../assets/test/plastic_40.jpg') },
  { ad: 'plastic_39.jpg', sinif: 'Plastic', beklenen: 'Plastic', kaynak: require('../assets/test/plastic_39.jpg') },
  { ad: 'textile_trash_16.jpg', sinif: 'Textile Trash', beklenen: 'Textile Trash', kaynak: require('../assets/test/textile_trash_16.jpg') },
  { ad: 'textile_trash_83.jpg', sinif: 'Textile Trash', beklenen: 'Textile Trash', kaynak: require('../assets/test/textile_trash_83.jpg') },
  { ad: 'vegetation_172.jpg', sinif: 'Vegetation', beklenen: 'Vegetation', kaynak: require('../assets/test/vegetation_172.jpg') },
  { ad: 'vegetation_415.jpg', sinif: 'Vegetation', beklenen: 'Vegetation', kaynak: require('../assets/test/vegetation_415.jpg') },
];
