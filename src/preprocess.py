"""
preprocess.py
-------------
อ่าน CSV ต้นฉบับ → clean + encode emotion labels → บันทึก CSV ที่ใช้งานได้
"""

import os
import pandas as pd

# Mapping emotion string → numeric label
EMOTION_MAP = {
    "Positive_Activate":   5,
    "Positive_Deactivate": 4,
    "Neutral":             3,
    "Negative_Deactivate": 2,
    "Negative_Activate":   1,
}

EMOTION_LABELS = {v: k for k, v in EMOTION_MAP.items()}  # reverse map


def preprocess_csv(
    raw_csv_path: str,
    output_csv_path: str,
) -> pd.DataFrame:
    """
    อ่าน CSV ต้นฉบับ → clean filename + encode emotion → บันทึกไฟล์ใหม่

    Args:
        raw_csv_path:    path ไฟล์ CSV ต้นฉบับ (J1MAZ9hAv2Q_Speaker_A.csv)
        output_csv_path: path ไฟล์ output ที่ clean แล้ว

    Returns:
        DataFrame ที่มี target_file, emotion (int)
    """
    df = pd.read_csv(raw_csv_path)

    # แยกชื่อไฟล์จาก path (กัน Windows path separator)
    df["target_file"] = df["target_file"].apply(lambda x: x.split("\\")[-1])

    # Encode emotion
    df["emotion"] = df["emotion"].replace(EMOTION_MAP)

    df_out = df[["target_file", "emotion"]].copy()

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df_out.to_csv(output_csv_path, index=False)

    print(f"✅ Preprocessed CSV saved → {output_csv_path}")
    print(f"   Total samples : {len(df_out)}")
    print(f"   Emotion distribution:\n{df_out['emotion'].value_counts().sort_index()}")

    return df_out
