"""
features.py
-----------
Audio feature extraction ด้วย librosa
รองรับ: MFCC, Chroma STFT, Mel Spectrogram, Zero Crossing Rate
และ combination ต่างๆ
"""

import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm

SR = 16_000   # Sample rate

# ── Individual extractors ────────────────────────────────────────────────────

def extract_mfcc(audio: np.ndarray, sr: int = SR, n_mfcc: int = 40) -> np.ndarray:
    """MFCC — จับ timbre และ vocal tract shape (40 dims)"""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfccs, axis=1)


def extract_chroma(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """Chroma STFT — จับ pitch class / tonality (12 dims)"""
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    return np.mean(chroma, axis=1)


def extract_mel(audio: np.ndarray, sr: int = SR, n_mels: int = 128) -> np.ndarray:
    """Mel Spectrogram — จับ energy distribution (128 dims)"""
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
    return np.mean(mel, axis=1)


def extract_zcr(audio: np.ndarray) -> np.ndarray:
    """Zero Crossing Rate — จับ noisiness / voiced-unvoiced (1 dim)"""
    zcr = librosa.feature.zero_crossing_rate(y=audio)
    return np.mean(zcr, axis=1)


# ── Named feature sets ───────────────────────────────────────────────────────

FEATURE_SETS = {
    "mfcc": lambda a: extract_mfcc(a),
    "mfcc_chroma": lambda a: np.concatenate([extract_mfcc(a), extract_chroma(a)]),
    "mfcc_mel": lambda a: np.concatenate([extract_mfcc(a), extract_mel(a)]),
    "mfcc_mel_chroma": lambda a: np.concatenate([extract_mfcc(a), extract_mel(a), extract_chroma(a)]),
    "mfcc_mel_chroma_zcr": lambda a: np.concatenate([
        extract_mfcc(a), extract_mel(a), extract_chroma(a), extract_zcr(a)
    ]),
}

FEATURE_DIMS = {
    "mfcc":               40,
    "mfcc_chroma":        52,
    "mfcc_mel":           168,
    "mfcc_mel_chroma":    180,
    "mfcc_mel_chroma_zcr": 181,
}


def load_and_extract(file_path: str, feature_set: str = "mfcc_mel_chroma") -> np.ndarray | None:
    """
    โหลดไฟล์เสียงและสกัด features

    Args:
        file_path:   path ไฟล์ .wav
        feature_set: ชื่อ feature combination

    Returns:
        numpy array หรือ None ถ้า error
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}. Choose from {list(FEATURE_SETS)}")

    try:
        audio, _ = librosa.load(file_path, sr=SR, res_type="kaiser_fast")
        return FEATURE_SETS[feature_set](audio)
    except Exception as e:
        print(f"  ⚠️  Error: {file_path} — {e}")
        return None


def build_feature_matrix(
    data: pd.DataFrame,
    wav_dir: str,
    feature_set: str = "mfcc_mel_chroma",
) -> tuple[np.ndarray, np.ndarray]:
    """
    สร้าง feature matrix X และ label array y

    Args:
        data:        DataFrame ที่มี target_file, emotion
        wav_dir:     โฟลเดอร์ที่มีไฟล์ .wav
        feature_set: ชื่อ feature combination

    Returns:
        X: [N, D] feature matrix
        y: [N] emotion labels
    """
    import os
    features, labels = [], []

    for _, row in tqdm(data.iterrows(), total=len(data), desc=f"Extracting [{feature_set}]"):
        file_path = os.path.join(wav_dir, row["target_file"])
        feat = load_and_extract(file_path, feature_set)
        if feat is not None:
            features.append(feat)
            labels.append(row["emotion"])

    X = np.array(features)
    y = np.array(labels)
    print(f"✅ Feature matrix: {X.shape} | Labels: {y.shape}")
    return X, y
