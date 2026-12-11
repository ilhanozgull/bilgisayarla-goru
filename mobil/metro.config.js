// Metro, .tflite model dosyasını uygulamaya "asset" olarak paketlesin.
const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);
config.resolver.assetExts.push('tflite');

module.exports = config;
