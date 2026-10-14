"""
train_model.py

Trains an explainable pairwise collaboration detection baseline using scikit-learn.
Workflow:
1. Loads and validates the pairwise dataset.
2. Extracts explainable pairwise similarity features:
   - tfidf_cosine
   - token_jaccard
   - token_overlap_coef
   - length_ratio
   - shared_4gram_count (log-scaled)
   - max_shared_phrase_len (log-scaled)
   - char_3gram_similarity
3. Performs group-based splitting using source_prompt_id to strictly prevent
   prompt/template leakage between training and testing splits.
4. Trains a regularized Logistic Regression classifier with StandardScaler.
5. Evaluates model performance on the held-out test split.
6. Saves the fitted pipeline and evaluation metrics artifact for transparent reporting.
"""

import json
import math
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from src.lexical_features import (
    calculate_tfidf_similarity,
    calculate_token_overlap,
    find_shared_phrases,
)
from src.prepare_data import validate_dataset
from src.text_preprocessing import get_ngrams, normalize_text, tokenize_words


FEATURE_NAMES = [
    "tfidf_cosine",
    "token_jaccard",
    "token_overlap_coef",
    "length_ratio",
    "shared_4gram_count_log",
    "max_shared_phrase_len_log",
    "char_3gram_similarity",
]


def calculate_char_3gram_similarity(text_a: str, text_b: str) -> float:
    """Calculates character 3-gram Jaccard similarity."""
    norm_a = normalize_text(text_a, remove_punctuation=True)
    norm_b = normalize_text(text_b, remove_punctuation=True)
    if len(norm_a) < 3 or len(norm_b) < 3:
        return 0.0

    chars_a = set(norm_a[i : i + 3] for i in range(len(norm_a) - 2))
    chars_b = set(norm_b[i : i + 3] for i in range(len(norm_b) - 2))
    union = chars_a.union(chars_b)
    if not union:
        return 0.0
    return float(len(chars_a.intersection(chars_b)) / len(union))


def extract_pairwise_features(text_a: str, text_b: str) -> np.ndarray:
    """
    Extracts the fixed 7 explainable features from any pair of texts.
    Returns 1D numpy array of shape (7,).
    """
    tfidf = calculate_tfidf_similarity(text_a, text_b)
    tok_metrics = calculate_token_overlap(text_a, text_b)
    jaccard = tok_metrics["jaccard_similarity"]
    overlap_coef = tok_metrics["overlap_coefficient"]

    words_a = tokenize_words(text_a)
    words_b = tokenize_words(text_b)
    len_a = len(words_a)
    len_b = len(words_b)

    if max(len_a, len_b) > 0:
        len_ratio = min(len_a, len_b) / max(len_a, len_b)
    else:
        len_ratio = 1.0

    phrases = find_shared_phrases(text_a, text_b, min_words=4, max_phrases=20)
    shared_4gram_count = len(phrases)
    max_shared_len = max([p["word_count"] for p in phrases], default=0)

    char_sim = calculate_char_3gram_similarity(text_a, text_b)

    features = [
        tfidf,
        jaccard,
        overlap_coef,
        len_ratio,
        math.log1p(shared_4gram_count),
        math.log1p(max_shared_len),
        char_sim,
    ]
    return np.array(features, dtype=float)


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extracts features for all pairs in the dataframe."""
    matrix = []
    for _, row in df.iterrows():
        feat = extract_pairwise_features(str(row["text_a"]), str(row["text_b"]))
        matrix.append(feat)
    return np.array(matrix, dtype=float)


def train_and_evaluate(
    data_path: str,
    output_dir: str,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict:
    """
    Loads dataset, splits without prompt leakage, trains baseline, evaluates,
    and saves model artifacts.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    is_valid, issues = validate_dataset(df)
    if not is_valid:
        raise ValueError(f"Dataset validation failed: {'; '.join(issues)}")

    print(f"Loaded valid dataset with {len(df)} pairwise examples.")

    X = build_feature_matrix(df)
    y = df["label"].values.astype(int)
    groups = df["source_prompt_id"].values if "source_prompt_id" in df.columns else np.arange(len(df))

    # Leakage-free Group Split
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    print(f"Train split: {len(X_train)} samples across {len(train_groups)} prompt topics.")
    print(f"Test split: {len(X_test)} samples across {len(test_groups)} prompt topics.")
    print(f"Group leakage check: Overlap between train and test groups = {train_groups.intersection(test_groups)}")

    # Simple, explainable pipeline: Scaler + Logistic Regression
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=random_state, C=1.0, max_iter=200)),
    ])

    pipeline.fit(X_train, y_train)

    # Predictions on test set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Feature coefficients from logistic regression for explainability
    clf = pipeline.named_steps["classifier"]
    coefficients = {
        name: float(coef) for name, coef in zip(FEATURE_NAMES, clf.coef_[0])
    }

    metrics = {
        "dataset_source": "Curated synthetic academic pairwise dataset (clearly marked as synthetic)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "feature_names": FEATURE_NAMES,
        "feature_coefficients": coefficients,
        "intercept": float(clf.intercept_[0]),
        "split_method": "GroupShuffleSplit by source_prompt_id to prevent template/prompt leakage",
        "notes": (
            "Trained strictly on synthetic data for pipeline validation. "
            "Must NOT be interpreted as proven accuracy on real student submissions. "
            "Predictions are screening flags, never definitive proof of misconduct."
        ),
    }

    os.makedirs(output_dir, exist_ok=True)
    model_file = os.path.join(output_dir, "classifier.joblib")
    metrics_file = os.path.join(output_dir, "evaluation_metrics.json")

    joblib.dump(pipeline, model_file)
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel training and evaluation complete.")
    print(f"Test Accuracy: {acc:.2%}, Precision: {prec:.2%}, Recall: {rec:.2%}, F1: {f1:.2%}")
    print(f"Confusion Matrix: {cm}")
    print(f"Saved artifacts to {model_file} and {metrics_file}")

    return metrics


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    curated_csv = os.path.join(base_dir, "data", "curated", "dataset.csv")
    models_dir = os.path.join(base_dir, "models")
    train_and_evaluate(curated_csv, models_dir)
