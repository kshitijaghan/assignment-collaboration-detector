"""
test_predictions.py

Tests model training execution, artifact loading, prediction outputs,
and graceful fallback when classifier is disabled or absent.
"""

import os
import pytest
from src.comparison_engine import ComparisonEngine
from src.train_model import FEATURE_NAMES, extract_pairwise_features, train_and_evaluate


def test_feature_extraction_vector():
    text_a = "QuickSort recursively partitions an array around a pivot element."
    text_b = "QuickSort recursively partitions an array around a pivot element."
    feat = extract_pairwise_features(text_a, text_b)
    assert len(feat) == len(FEATURE_NAMES)
    # Identical texts should have TF-IDF ~ 1.0 and Jaccard ~ 1.0
    assert feat[0] == pytest.approx(1.0, abs=1e-3)
    assert feat[1] == pytest.approx(1.0, abs=1e-3)


def test_model_training_and_artifacts(tmp_path):
    # Use real synthetic curated data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    curated_csv = os.path.join(base_dir, "data", "curated", "dataset.csv")

    metrics = train_and_evaluate(curated_csv, str(tmp_path))
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "confusion_matrix" in metrics

    assert os.path.exists(os.path.join(str(tmp_path), "classifier.joblib"))
    assert os.path.exists(os.path.join(str(tmp_path), "evaluation_metrics.json"))


def test_comparison_engine_with_and_without_model(tmp_path):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "classifier.joblib")
    metrics_path = os.path.join(base_dir, "models", "evaluation_metrics.json")

    # 1. Engine with active model
    engine_with_model = ComparisonEngine(model_path=model_path, metrics_path=metrics_path)
    res_with = engine_with_model.compare_documents(
        file_a_source=b"Encapsulation bundles data and methods to protect state.",
        file_b_source=b"Encapsulation bundles data and methods to protect state.",
        filename_a="encap_a.txt",
        filename_b="encap_b.txt",
    )
    assert res_with["model_assessment"]["is_available"] is True
    assert res_with["model_assessment"]["prediction"] in [0, 1]

    # 2. Engine without model (fallback check)
    engine_no_model = ComparisonEngine(model_path="non_existent_model.joblib")
    res_without = engine_no_model.compare_documents(
        file_a_source=b"Encapsulation bundles data and methods to protect state.",
        file_b_source=b"Encapsulation bundles data and methods to protect state.",
        filename_a="encap_a.txt",
        filename_b="encap_b.txt",
    )
    # Lexical features must continue working 100%
    assert res_without["lexical_similarity"]["tfidf_cosine_pct"] == pytest.approx(100.0, abs=1e-2)
    assert res_without["model_assessment"]["is_available"] is False
    assert "Not Available" in res_without["model_assessment"]["assessment_label"]
