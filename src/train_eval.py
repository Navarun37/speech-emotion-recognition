"""
train_eval.py
-------------
Train และ evaluate classifier หลายแบบ
พร้อม confusion matrix visualization
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import EMOTION_LABELS

CLASSIFIERS = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM_linear":   SVC(kernel="linear", random_state=42, probability=True),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
}


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    feature_set_name: str,
    figures_dir: str = "outputs/figures",
    test_size: float = 0.2,
) -> dict:
    """
    Train ทุก classifier และ evaluate พร้อมบันทึก confusion matrix

    Args:
        X:               feature matrix [N, D]
        y:               emotion labels [N]
        feature_set_name: ชื่อ feature set (สำหรับ title + filename)
        figures_dir:     โฟลเดอร์บันทึกรูป
        test_size:       สัดส่วน test set

    Returns:
        dict ของ {classifier_name: accuracy}
    """
    os.makedirs(figures_dir, exist_ok=True)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=42, stratify=y_enc
    )

    print(f"\n{'='*60}")
    print(f"  Feature set: {feature_set_name}  (dim={X.shape[1]})")
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"{'='*60}")

    results = {}

    for clf_name, clf in CLASSIFIERS.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[clf_name] = acc

        print(f"\n  [{clf_name}]  Accuracy: {acc:.4f}")
        print(classification_report(
            y_test, y_pred,
            target_names=[EMOTION_LABELS[c] for c in le.classes_],
            zero_division=0,
        ))

        # Confusion matrix
        _plot_confusion_matrix(
            y_test, y_pred,
            class_names=[EMOTION_LABELS[c] for c in le.classes_],
            title=f"{clf_name} — {feature_set_name}",
            save_path=os.path.join(figures_dir, f"cm_{clf_name}_{feature_set_name}.png"),
        )

    return results


def _plot_confusion_matrix(
    y_true, y_pred, class_names, title: str, save_path: str
) -> None:
    """Plot และบันทึก confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_accuracy_comparison(
    all_results: dict[str, dict],
    save_path: str = "outputs/figures/accuracy_comparison.png",
) -> None:
    """
    Plot grouped bar chart เปรียบเทียบ accuracy ทุก feature set × classifier

    Args:
        all_results: {feature_set: {classifier: accuracy}}
        save_path:   path บันทึกรูป
    """
    feature_sets = list(all_results.keys())
    clf_names    = list(CLASSIFIERS.keys())
    x            = np.arange(len(feature_sets))
    width        = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#4FACFE", "#D16BA5", "#43E97B"]

    for i, clf_name in enumerate(clf_names):
        accs = [all_results[fs].get(clf_name, 0) for fs in feature_sets]
        bars = ax.bar(x + i * width, accs, width, label=clf_name, color=colors[i], alpha=0.9)
        for bar, acc in zip(bars, accs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{acc:.3f}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(feature_sets, rotation=15, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Comparison: Feature Sets × Classifiers")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"📊 Accuracy comparison saved → {save_path}")
