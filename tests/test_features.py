"""
test_features.py

Tests text preprocessing, lexical features, token overlap, shared phrases,
and report generation.
"""

import json
import pytest
from src.comparison_engine import ComparisonEngine
from src.lexical_features import (
    calculate_tfidf_similarity,
    calculate_token_overlap,
    find_shared_phrases,
)
from src.report_generator import generate_csv_report, generate_json_report, generate_markdown_report
from src.text_preprocessing import get_ngrams, normalize_text, tokenize_words


def test_normalize_text():
    raw = "  Hello,   WORLD! ‘This’ is “clean” – text.   \n\nNew line.  "
    norm = normalize_text(raw, remove_punctuation=False)
    assert norm == "hello, world! 'this' is \"clean\" - text. new line."

    norm_no_punct = normalize_text(raw, remove_punctuation=True)
    assert norm_no_punct == "hello world this is clean text new line"


def test_tokenize_words():
    text = "The student's pre-processing algorithm runs in O(n) time."
    tokens = tokenize_words(text)
    assert "student's" in tokens
    assert "pre-processing" in tokens
    assert "algorithm" in tokens


def test_tfidf_identical_texts():
    text = "Breadth-First Search uses a FIFO queue to visit graph nodes level by level."
    score = calculate_tfidf_similarity(text, text)
    assert score == pytest.approx(1.0, abs=1e-4)


def test_tfidf_unrelated_texts():
    text_a = "Photosynthesis occurs inside plant chloroplasts using sunlight."
    text_b = "Relational databases use B-Trees for indexing database tables."
    score = calculate_tfidf_similarity(text_a, text_b)
    assert score == pytest.approx(0.0, abs=0.05)


def test_token_overlap_metrics():
    text_a = "apples oranges bananas grapes"
    text_b = "bananas grapes pineapples strawberries"
    metrics = calculate_token_overlap(text_a, text_b)

    # Common: bananas, grapes (2)
    # Total unique union: 6
    # Jaccard = 2 / 6 = 0.3333...
    assert metrics["shared_unique_tokens"] == 2
    assert metrics["jaccard_similarity"] == pytest.approx(2 / 6, abs=1e-3)
    assert metrics["overlap_coefficient"] == pytest.approx(2 / 4, abs=1e-3)


def test_find_shared_phrases():
    text_a = (
        "In this laboratory project we studied how breadth-first search explores "
        "a graph level by level using a queue data structure."
    )
    text_b = (
        "According to textbook theory breadth-first search explores "
        "a graph level by level using a queue data structure when running."
    )
    phrases = find_shared_phrases(text_a, text_b, min_words=4)
    assert len(phrases) >= 1
    longest_phrase = phrases[0]["phrase"]
    assert "breadth-first search explores a graph level by level using a queue" in longest_phrase
    assert phrases[0]["word_count"] >= 10


def test_report_generation():
    engine = ComparisonEngine()
    text_a = "QuickSort uses divide and conquer to partition arrays efficiently."
    text_b = "QuickSort uses divide and conquer to sort elements quickly."
    res = engine.compare_documents(
        file_a_source=text_a.encode("utf-8"),
        file_b_source=text_b.encode("utf-8"),
        filename_a="test_a.txt",
        filename_b="test_b.txt",
    )

    # JSON report
    json_out = generate_json_report(res)
    parsed = json.loads(json_out)
    assert parsed["comparison_metadata"]["assignment_a_filename"] == "test_a.txt"
    assert "tfidf_cosine_pct" in parsed["lexical_similarity_metrics"]

    # CSV report
    csv_out = generate_csv_report(res)
    assert "--- ASSIGNMENT COLLABORATION REPORT SUMMARY ---" in csv_out
    assert "TF-IDF Cosine Similarity" in csv_out

    # Markdown report
    md_out = generate_markdown_report(res)
    assert "# Assignment Collaboration Evidence Report" in md_out
    assert "TF-IDF Lexical Similarity" in md_out
