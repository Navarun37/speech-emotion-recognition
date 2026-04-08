"""
pipeline.py
-----------
Entry point — รัน Speech Emotion Recognition pipeline ครบทุก experiment

Usage:
    python src/pipeline.py                              # รันทุก feature sets
    python src/pipeline.py --features mfcc_mel_chroma  # รัน 1 feature set
    python src/pipeline.py --wav-dir data/raw/wav_j1   # custom path
"""

import argparse
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Default paths
RAW_CSV     = "data/raw/J1MAZ9hAv2Q_Speaker_A.csv"
CLEAN_CSV   = "data/processed/emotion_labels.csv"
WAV_DIR     = "data/raw/wav_j1"
FIGURES_DIR = "outputs/figures"

# Feature sets ที่จะรัน (ถ้าไม่ระบุ --features)
ALL_FEATURE_SETS = [
    "mfcc",
    "mfcc_chroma",
    "mfcc_mel",
    "mfcc_mel_chroma",
]


def run(wav_dir: str, feature_sets: list[str]) -> None:
    import pandas as pd
    from preprocess import preprocess_csv
    from features import build_feature_matrix, FEATURE_SETS
    from train_eval import train_and_evaluate, plot_accuracy_comparison

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # 1. Preprocess CSV
    logger.info("🧹 Preprocessing CSV...")
    if os.path.exists(RAW_CSV):
        data = preprocess_csv(RAW_CSV, CLEAN_CSV)
    elif os.path.exists(CLEAN_CSV):
        logger.info(f"  Using existing cleaned CSV: {CLEAN_CSV}")
        data = pd.read_csv(CLEAN_CSV)
    else:
        raise FileNotFoundError(
            f"ไม่พบ CSV ที่ {RAW_CSV}\n"
            f"วางไฟล์ข้อมูลใน data/raw/ ก่อนครับ"
        )

    # 2. ตรวจสอบ feature sets
    invalid = [f for f in feature_sets if f not in FEATURE_SETS]
    if invalid:
        raise ValueError(f"Invalid feature sets: {invalid}\nValid: {list(FEATURE_SETS)}")

    # 3. รันทุก feature set
    all_results: dict[str, dict] = {}

    for fs in feature_sets:
        logger.info(f"🔊 Extracting features: {fs}")
        X, y = build_feature_matrix(data, wav_dir, feature_set=fs)

        logger.info(f"🤖 Training classifiers for: {fs}")
        results = train_and_evaluate(X, y, feature_set_name=fs, figures_dir=FIGURES_DIR)
        all_results[fs] = results

    # 4. Summary
    print("\n" + "=" * 60)
    print("📊 SUMMARY — Accuracy across all experiments")
    print("=" * 60)
    header = f"{'Feature Set':<25}" + "".join(f"{clf:<18}" for clf in all_results[feature_sets[0]])
    print(header)
    print("-" * 60)
    for fs, res in all_results.items():
        row = f"{fs:<25}" + "".join(f"{acc:<18.4f}" for acc in res.values())
        print(row)

    # 5. Plot comparison
    if len(all_results) > 1:
        plot_accuracy_comparison(all_results, save_path=os.path.join(FIGURES_DIR, "accuracy_comparison.png"))

    logger.info("🏁 Pipeline complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speech Emotion Recognition Pipeline")
    parser.add_argument(
        "--features",
        nargs="+",
        default=ALL_FEATURE_SETS,
        help=f"Feature sets to run. Choices: {ALL_FEATURE_SETS}",
    )
    parser.add_argument("--wav-dir", default=WAV_DIR, help="โฟลเดอร์ .wav files")
    args = parser.parse_args()

    run(wav_dir=args.wav_dir, feature_sets=args.features)
