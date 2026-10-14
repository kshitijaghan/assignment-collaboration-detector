"""
test_demo_and_explanation.py

Tests:
- Demonstration pairs meet honest benchmark thresholds.
- Plain-English result explanation contains numbers and avoids prohibited words.
- Shared phrases include HTML-highlighted snippets for side-by-side display.
"""

import os
import pytest
from src.comparison_engine import ComparisonEngine, generate_result_explanation
from src.lexical_features import HIGHLIGHT_START, find_shared_phrases


@pytest.fixture
def engine():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "models", "classifier.joblib")
    metrics_path = os.path.join(base_dir, "models", "evaluation_metrics.json")
    return ComparisonEngine(model_path=model_path, metrics_path=metrics_path)


def test_near_identical_demo_pair_benchmarks(engine):
    text_a = (
        "QuickSort is a divide-and-conquer algorithm that selects a pivot element "
        "and partitions the array into sub-arrays of elements less than and greater than the pivot. "
        "Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case "
        "performance to O(n^2). In our experiment, we implemented QuickSort in Python and verified execution "
        "time on arrays of random integers."
    )
    text_b = (
        "QuickSort is a divide-and-conquer algorithm that selects a pivot element "
        "and partitions the array into sub-arrays of elements less than and greater than the pivot. "
        "Its average-case time complexity is O(n log n), but poor pivot selection can degrade worst-case "
        "performance to O(n^2). In our experiment, we implemented QuickSort in Python and verified runtime "
        "on arrays of random numbers."
    )
    res = engine.compare_documents(
        file_a_source=text_a.encode("utf-8"),
        file_b_source=text_b.encode("utf-8"),
        filename_a="near_a.txt",
        filename_b="near_b.txt",
    )
    lex = res["lexical_similarity"]["tfidf_cosine_pct"]
    pred = res["model_assessment"]["prediction"]

    assert lex >= 90.0, f"Expected lexical >= 90%, got {lex}%"
    assert pred == 1, f"Expected model prediction 1 (reuse), got {pred}"


def test_partial_overlap_demo_pair_benchmarks(engine):
    text_a = (
        "Introduction:\n"
        "Sorting algorithms are fundamental to computer science and data structures.\n"
        "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions "
        "the array into sub-arrays of elements less than and greater than the pivot. Its average-case "
        "time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).\n"
        "Our implementation in Python uses median-of-three pivoting to avoid pathological inputs."
    )
    text_b = (
        "Background:\n"
        "Software engineering applications require predictable and fast sorting routines.\n"
        "QuickSort is a divide-and-conquer algorithm that selects a pivot element and partitions "
        "the array into sub-arrays of elements less than and greater than the pivot. Its average-case "
        "time complexity is O(n log n), but poor pivot selection can degrade worst-case performance to O(n^2).\n"
        "In contrast, our team evaluated dual-pivot approaches and measured recursion overhead on arrays of 50,000 items."
    )
    res = engine.compare_documents(
        file_a_source=text_a.encode("utf-8"),
        file_b_source=text_b.encode("utf-8"),
        filename_a="part_a.txt",
        filename_b="part_b.txt",
    )
    lex = res["lexical_similarity"]["tfidf_cosine_pct"]
    pred = res["model_assessment"]["prediction"]
    shared_phrases = res["shared_phrases"]

    assert 40.0 <= lex <= 70.0, f"Expected lexical between 40% and 70%, got {lex}%"
    assert pred == 1, f"Expected model prediction 1 (reuse), got {pred}"
    assert len(shared_phrases) >= 1
    assert shared_phrases[0]["word_count"] >= 30


def test_independent_demo_pair_benchmarks(engine):
    text_a = (
        "QuickSort is a divide-and-conquer sorting technique that selects a central pivot and recursively "
        "partitions elements into smaller and larger partitions. It achieves average runtime of O(n log n) "
        "and sorts elements in place without requiring extra heap allocation."
    )
    text_b = (
        "MergeSort operates by recursively splitting the unsorted list into halves until individual elements "
        "remain, then repeatedly merges adjacent sublists in sorted order. While it guarantees worst-case "
        "O(n log n) runtime, it demands O(n) auxiliary memory for buffer arrays."
    )
    res = engine.compare_documents(
        file_a_source=text_a.encode("utf-8"),
        file_b_source=text_b.encode("utf-8"),
        filename_a="ind_a.txt",
        filename_b="ind_b.txt",
    )
    lex = res["lexical_similarity"]["tfidf_cosine_pct"]
    pred = res["model_assessment"]["prediction"]

    assert lex < 30.0, f"Expected lexical < 30%, got {lex}%"
    assert pred == 0, f"Expected model prediction 0 (independent), got {pred}"


def test_plain_explanation_content_and_rules():
    exp_high = generate_result_explanation(
        lexical_pct=91.77,
        jaccard_pct=88.5,
        shared_phrases=[{"phrase": "quick sort algorithm", "word_count": 42}],
        model_pred=1,
    )
    assert "91.77%" in exp_high
    assert "88.5%" in exp_high
    assert "template" in exp_high.lower() or "textbook" in exp_high.lower()
    assert "plagiarism" not in exp_high.lower()
    assert "cheating" not in exp_high.lower()

    exp_low = generate_result_explanation(
        lexical_pct=6.17,
        jaccard_pct=10.0,
        shared_phrases=[],
        model_pred=0,
    )
    assert "6.17%" in exp_low
    assert "independent" in exp_low.lower()
    assert "plagiarism" not in exp_low.lower()
    assert "cheating" not in exp_low.lower()


def test_plain_explanation_case_d_length_disparity():
    exp_d = generate_result_explanation(
        lexical_pct=45.0,
        jaccard_pct=30.0,
        containment_pct=90.0,
        shared_phrases=[{"phrase": "common paragraph text", "word_count": 25}],
        word_count_a=20,
        word_count_b=60,
        filename_a="Assignment_A.txt",
        filename_b="Assignment_B.txt",
    )
    assert "3.0x longer" in exp_d
    assert "90.0%" in exp_d
    assert "shorter document" in exp_d.lower()
    assert "plagiarism" not in exp_d.lower()


def test_plain_explanation_model_disagreement():
    exp_disagree = generate_result_explanation(
        lexical_pct=20.0,
        jaccard_pct=15.0,
        shared_phrases=[],
        model_pred=1,
        model_prob_pct=75.0,
    )
    assert "paraphrase" in exp_disagree.lower()
    assert "treat with caution" in exp_disagree.lower()
    assert "plagiarism" not in exp_disagree.lower()


def test_shared_phrases_snippet_highlighting():
    t_a = "In modern computer systems, quicksort partitions an array around a selected pivot element efficiently."
    t_b = "For software benchmark tests, quicksort partitions an array around a selected pivot element quickly."
    phrases = find_shared_phrases(t_a, t_b, min_words=5)
    assert len(phrases) >= 1
    match = phrases[0]
    assert "snippet_a" in match
    assert "snippet_b" in match
    assert HIGHLIGHT_START in match["snippet_a"]
    assert HIGHLIGHT_START in match["snippet_b"]


def test_comparison_result_contains_audit_features(engine):
    res = engine.compare_documents(
        file_a_source=b"QuickSort partitions an array recursively using pivot elements.",
        file_b_source=b"QuickSort partitions an array recursively using pivot elements.",
        filename_a="doc_a.txt",
        filename_b="doc_b.txt",
    )
    assert "doc_length_ratio" in res
    assert "longest_shared_phrase_words" in res
    assert res["doc_length_ratio"] == 1.0
    assert res["longest_shared_phrase_words"] > 0