# COE216 - Assignment 3: VAD and Voiced/Unvoiced Analysis

Voice Activity Detection (VAD) ve Voiced/Unvoiced (V/UV) analizi için Python implementasyonu.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

1. ** Ses dosyası hazırlayın:** Uzun sessizlik aralıkları içeren bir konuşma kaydı yapın (örn. telefonla kayıt uygulaması kullanın).

2. ** Analiz çalıştırın:**
```bash
python vad_voiced_unvoiced.py your_audio.wav
```

3. ** Çıktılar:**
   - `your_audio_vad_output.wav` - Sessizlik temizlenmiş ses
   - `analysis_output.png` - 3 subplot: Orijinal sinyal, Energy/ZCR, VAD ve V/UV bölgeleri

## Parametreler

- `--output-dir`: Çıktı dizini (varsayılan: `.`)
- `--noise-ms`: Gürültü eşiği hesaplama bölgesi ms (varsayılan: 150)
- `--margin`: Dinamik eşik çarpanı (varsayılan: 1.5)

## Ödev Gereksinimleri

### Adım 1: VAD
- 20ms pencere, %50 overlap (10ms)
- İlk 100-200ms'den dinamik gürültü eşiği
- Hangover (3-4 pencere) - kısa sessizlikleri korur
- Median filtre - ani hataları temizler

### Adım 2: Voiced/Unvoiced
- Voiced (ünlüler): Yüksek Energy, Düşük ZCR
- Unvoiced (ünsüzler S, Ş, F): Düşük Energy, Yüksek ZCR
