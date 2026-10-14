"""
test_data_validation.py

Tests dataset validation rules and schema verification.
"""

import pandas as pd
import pytest
from src.prepare_data import get_synthetic_dataset, validate_dataset


def test_synthetic_dataset_is_valid():
    df = get_synthetic_dataset()
    is_valid, issues = validate_dataset(df)
    assert is_valid is True
    assert len(issues) == 0


def test_missing_column_fails_validation():
    df = pd.DataFrame({
        "text_a": ["doc 1", "doc 2"] * 6,
        "text_b": ["doc 3", "doc 4"] * 6,
        # missing 'label'
    })
    is_valid, issues = validate_dataset(df)
    assert is_valid is False
    assert any("missing mandatory column: 'label'" in s.lower() for s in issues)


def test_invalid_label_fails_validation():
    df = get_synthetic_dataset().copy()
    df.loc[0, "label"] = 99  # Invalid label
    is_valid, issues = validate_dataset(df)
    assert is_valid is False
    assert any("invalid labels" in s.lower() for s in issues)


def test_empty_text_fails_validation():
    df = get_synthetic_dataset().copy()
    df.loc[0, "text_a"] = "   "  # Whitespace only
    is_valid, issues = validate_dataset(df)
    assert is_valid is False
    assert any("empty or whitespace-only" in s.lower() for s in issues)


def test_duplicate_pairs_fails_validation():
    df = get_synthetic_dataset().copy()
    # duplicate row 0
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    is_valid, issues = validate_dataset(df)
    assert is_valid is False
    assert any("duplicate text pairs" in s.lower() for s in issues)


def test_insufficient_rows_fails_validation():
    df = get_synthetic_dataset().iloc[:4].copy()
    is_valid, issues = validate_dataset(df)
    assert is_valid is False
    assert any("minimum requirement" in s.lower() for s in issues)
