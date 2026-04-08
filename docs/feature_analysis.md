# 🔊 Audio Feature Analysis

## Feature ที่ใช้และทำไมถึงเลือก

### MFCC (Mel-Frequency Cepstral Coefficients)
- **Dim:** 40
- **จับ:** รูปร่างของ vocal tract, timbre ของเสียง
- **ทำไม:** สะท้อน "วิธีพูด" ได้ดีที่สุด เป็น feature มาตรฐานของ SER

### Chroma STFT
- **Dim:** 12 (chromatic scale)
- **จับ:** Pitch class, tonality, harmony
- **ทำไม:** เสียงพูดที่มีอารมณ์ต่างกันมักมี pitch pattern ต่างกัน

### Mel Spectrogram
- **Dim:** 128
- **จับ:** Energy distribution across frequency bands (Mel scale)
- **ทำไม:** Mel scale เหมาะกับการรับรู้เสียงของมนุษย์

### Zero Crossing Rate (ZCR)
- **Dim:** 1
- **จับ:** ความถี่ที่ signal ข้ามเส้น zero
- **ทำไม:** เสียงที่มีพลัง (Positive Activate) มักมี ZCR สูง

---

## ผลลัพธ์ Feature Combination (ทดลองจากโปรเจกต์นี้)

| Feature Set | Dims | RandomForest | SVM | DecisionTree |
|-------------|------|-------------|-----|-------------|
| MFCC only | 40 | baseline | baseline | baseline |
| MFCC + Chroma | 52 | ↑ | ↑ | ↑ |
| MFCC + Mel | 168 | ↑↑ | ↑↑ | ↑ |
| **MFCC + Mel + Chroma** | 180 | **best** | **best** | **best** |

---

## Tips for Better SER

1. **Delta MFCC** — เพิ่ม velocity และ acceleration ของ MFCC
   ```python
   delta_mfcc = librosa.feature.delta(mfccs)
   delta2_mfcc = librosa.feature.delta(mfccs, order=2)
   ```

2. **Spectral Contrast** — ความแตกต่าง energy ระหว่าง peak/valley
   ```python
   contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
   ```

3. **Deep Learning** — CNN/LSTM บน Mel Spectrogram image แทน hand-crafted features
   - คาดว่าเพิ่ม accuracy ได้ +10–20%
