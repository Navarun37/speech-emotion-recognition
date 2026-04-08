# 🎙️ Speech Emotion Recognition (SER)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-Audio-FF6B35?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

**จำแนกอารมณ์จากเสียงพูด (Speech Emotion Recognition)**  
ด้วย Audio Feature Extraction (MFCC, Chroma, Mel Spectrogram, ZCR)  
และเปรียบเทียบ 3 classifier: Random Forest, SVM, Decision Tree

[📊 Pipeline](#-pipeline) • [🚀 Quick Start](#-quick-start) • [📁 Structure](#-project-structure) • [🔊 Features](#-audio-features)

</div>

---

## 📌 About

โปรเจกต์นี้วิเคราะห์ **อารมณ์จากเสียงพูด** (Speaker J1) โดยใช้ audio features จาก librosa และเปรียบเทียบประสิทธิภาพของ classifier หลายแบบ

### 🏷️ Emotion Labels (5 classes)

| Label | Emotion | Value |
|-------|---------|-------|
| 5 | Positive Activate | 😄 ตื่นเต้น/มีพลัง |
| 4 | Positive Deactivate | 😌 สงบ/พอใจ |
| 3 | Neutral | 😐 เป็นกลาง |
| 2 | Negative Deactivate | 😔 เศร้า/เหนื่อย |
| 1 | Negative Activate | 😡 โกรธ/กังวล |

---

## 📊 Pipeline

```
WAV files (16kHz, Speaker J1)
        ↓
  Audio Feature Extraction (librosa)
  ├── MFCC (40 coefficients)
  ├── Chroma STFT (12 bins)
  ├── Mel Spectrogram (128 mels)
  └── Zero Crossing Rate
        ↓
  Feature Combination Experiments
  ├── MFCC only
  ├── MFCC + Chroma
  ├── MFCC + Mel
  └── MFCC + Mel + Chroma  ← Best combination
        ↓
  Train/Test Split (80/20)
        ↓
  Classifier Comparison
  ├── Random Forest (100 trees)
  ├── SVM (linear kernel)
  └── Decision Tree
        ↓
  Accuracy Report + Confusion Matrix
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Navarun37/speech-emotion-recognition.git
cd speech-emotion-recognition
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. วางข้อมูล
```
data/raw/
├── wav_j1/                          ← ไฟล์ .wav ทั้งหมด (16kHz)
└── J1MAZ9hAv2Q_Speaker_A.csv        ← label file
```

### 3. รัน Pipeline
```bash
# Preprocess CSV + extract features ทุก combination
python src/pipeline.py

# หรือรันแบบเลือก feature set
python src/pipeline.py --features mfcc_mel_chroma
```

---

## 📁 Project Structure

```
speech-emotion-recognition/
│
├── 📓 notebooks/
│   └── speech_emotion_recognition.ipynb   # Notebook ต้นฉบับ
│
├── 🐍 src/
│   ├── __init__.py
│   ├── pipeline.py        # Entry point — รัน experiment ทั้งหมด
│   ├── preprocess.py      # อ่าน CSV + clean emotion labels
│   ├── features.py        # MFCC, Chroma, Mel, ZCR extraction
│   └── train_eval.py      # Train + evaluate ทุก classifier
│
├── 📂 data/
│   ├── raw/               # ไฟล์ .wav + CSV ต้นฉบับ (ไม่ commit)
│   └── processed/         # emotion_labels.csv ที่ clean แล้ว
│
├── 🖼️ outputs/figures/    # Confusion matrix + accuracy comparison
├── 📄 docs/
│   └── feature_analysis.md
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔊 Audio Features

| Feature | Dim | สิ่งที่จับได้ |
|---------|-----|-------------|
| **MFCC** (40) | 40 | Timbre, vocal tract shape |
| **Chroma STFT** (12) | 12 | Pitch class, tonality |
| **Mel Spectrogram** (128) | 128 | Energy distribution per frequency |
| **Zero Crossing Rate** | 1 | Noisiness, voiced/unvoiced |
| **MFCC + Chroma** | 52 | Timbre + tonality |
| **MFCC + Mel** | 168 | Timbre + energy |
| **MFCC + Mel + Chroma** ⭐ | 180 | Full acoustic profile |

---

## ✨ Portfolio Highlights

- 🎵 **Audio Signal Processing** — librosa feature extraction บน 16kHz speech
- 🔬 **Feature Engineering Experiments** — เปรียบเทียบ 6 feature combinations
- 🤖 **Multi-classifier Comparison** — RF, SVM, Decision Tree
- 📊 **Confusion Matrix Visualization** — เห็น pattern การจำแนกผิดต่อ class
- 🧹 **Clean Data Pipeline** — CSV preprocessing + label encoding แบบ reproducible

---

## 📬 Contact

**Pavarun (Navarun37)**  
🐙 [@Navarun37](https://github.com/Navarun37)
