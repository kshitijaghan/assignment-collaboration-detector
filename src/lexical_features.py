"""
lexical_features.py

Computes explainable lexical similarity metrics between two assignment texts:
1. TF-IDF Cosine Similarity.
2. Token Overlap Metrics (Jaccard Similarity and Overlap Coefficient).
3. Exact Shared Phrase Detection (with sub-phrase deduplication and snippet context).
"""

import difflib
from typing import Dict, List, Set, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.text_preprocessing import get_ngrams, normalize_text, tokenize_words


# HTML span used to highlight matched phrases in the UI.
# Rendered via Streamlit with unsafe_allow_html=True.
HIGHLIGHT_START = '<span style="background-color:#fde68a; padding:1px 4px; border-radius:3px; font-weight:600;">'
HIGHLIGHT_END = '</span>'


def calculate_tfidf_similarity(
    text_a: str,
    text_b: str,
    ngram_range: Tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
) -> float:
    """
    Calculates TF-IDF Cosine Similarity between two texts.

    Methodology:
    - Normalizes both texts to lowercase and removes punctuation anomalies.
    - Constructs a TF-IDF vectorizer over the two documents using unigrams and bigrams.
    - Uses sublinear TF scaling (1 + log(tf)) to prevent high-frequency common terms
      from dominating.
    - Calculates the dot product of the L2-normalized vectors (cosine similarity).

    Returns:
        float between 0.0 (no lexical overlap) and 1.0 (identical vocabulary & weighting).
    """
    norm_a = normalize_text(text_a, remove_punctuation=True)
    norm_b = normalize_text(text_b, remove_punctuation=True)

    if not norm_a or not norm_b:
        return 0.0

    if norm_a == norm_b:
        return 1.0

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            norm="l2",
            min_df=1,
        )
        tfidf_matrix = vectorizer.fit_transform([norm_a, norm_b])
        sim = (tfidf_matrix[0] @ tfidf_matrix[1].T).toarray()[0][0]
        return float(np.clip(sim, 0.0, 1.0))
    except Exception:
        return 0.0


def calculate_token_overlap(text_a: str, text_b: str) -> Dict[str, float]:
    """
    Calculates token-based overlap metrics between Assignment A and Assignment B.

    Metrics computed:
    - Jaccard Similarity: |A ∩ B| / |A ∪ B|
    - Overlap Coefficient (Szymkiewicz-Simpson): |A ∩ B| / min(|A|, |B|)
    - Coverage A: |A ∩ B| / |A|
    - Coverage B: |A ∩ B| / |B|

    Returns:
        Dictionary containing float scores between 0.0 and 1.0 and unique token counts.
    """
    tokens_a = tokenize_words(text_a)
    tokens_b = tokenize_words(text_b)

    set_a: Set[str] = set(tokens_a)
    set_b: Set[str] = set(tokens_b)

    if not set_a or not set_b:
        return {
            "jaccard_similarity": 0.0,
            "overlap_coefficient": 0.0,
            "coverage_a": 0.0,
            "coverage_b": 0.0,
            "shared_unique_tokens": 0,
            "unique_tokens_a": len(set_a),
            "unique_tokens_b": len(set_b),
        }

    intersection = set_a.intersection(set_b)
    union = set_a.union(set_b)

    shared_count = len(intersection)
    min_size = min(len(set_a), len(set_b))

    jaccard = shared_count / len(union) if union else 0.0
    overlap_coef = shared_count / min_size if min_size > 0 else 0.0
    coverage_a = shared_count / len(set_a) if len(set_a) > 0 else 0.0
    coverage_b = shared_count / len(set_b) if len(set_b) > 0 else 0.0

    return {
        "jaccard_similarity": float(np.clip(jaccard, 0.0, 1.0)),
        "overlap_coefficient": float(np.clip(overlap_coef, 0.0, 1.0)),
        "coverage_a": float(np.clip(coverage_a, 0.0, 1.0)),
        "coverage_b": float(np.clip(coverage_b, 0.0, 1.0)),
        "shared_unique_tokens": shared_count,
        "unique_tokens_a": len(set_a),
        "unique_tokens_b": len(set_b),
    }


def _build_snippet(
    tokens: List[str],
    match_start: int,
    match_end: int,
    phrase: str,
    context_window: int = 6,
) -> str:
    """
    Builds a snippet with the matched phrase highlighted using an HTML span.

    The snippet contains up to `context_window` tokens of context on each side
    of the match, with ellipses at the boundaries when context is truncated.
    """
    start = max(0, match_start - context_window)
    end = min(len(tokens), match_end + context_window)

    prefix = " ".join(tokens[start:match_start])
    suffix = " ".join(tokens[match_end:end])

    parts = []
    if start > 0:
        parts.append("…")
    if prefix:
        parts.append(prefix)
    parts.append(f"{HIGHLIGHT_START}{phrase}{HIGHLIGHT_END}")
    if suffix:
        parts.append(suffix)
    if end < len(tokens):
        parts.append("…")

    return " ".join(parts).strip()


def find_shared_phrases(
    text_a: str,
    text_b: str,
    min_words: int = 4,
    max_phrases: int = 30,
) -> List[Dict]:
    """
    Detects continuous shared word phrases of at least `min_words` in length.

    Algorithm:
    1. Tokenizes normalized versions of both documents.
    2. Uses difflib.SequenceMatcher on token lists to locate maximal non-overlapping
       matching token blocks without artificial sliding-window duplicates.
    3. Formats matched passages from both documents side by side with the matching
       span highlighted using an HTML span (rendered via Streamlit's
       unsafe_allow_html=True).
    4. Ranks phrases by word count descending.

    Returns:
        List of dicts, one per match, with keys:
        phrase, word_count, count_a, count_b, snippet_a, snippet_b, context_a, context_b
    """
    tokens_a = tokenize_words(text_a)
    tokens_b = tokenize_words(text_b)

    if len(tokens_a) < min_words or len(tokens_b) < min_words:
        return []

    matcher = difflib.SequenceMatcher(None, tokens_a, tokens_b)
    matching_blocks = [b for b in matcher.get_matching_blocks() if b.size >= min_words]
    matching_blocks.sort(key=lambda b: b.size, reverse=True)

    phrases_found = []
    used_a: Set[int] = set()
    used_b: Set[int] = set()

    for b in matching_blocks:
        span_a = set(range(b.a, b.a + b.size))
        span_b = set(range(b.b, b.b + b.size))

        # Skip matches that overlap with an already-accepted longer match.
        if span_a.intersection(used_a) or span_b.intersection(used_b):
            continue

        used_a.update(span_a)
        used_b.update(span_b)

        matched_tokens = tokens_a[b.a : b.a + b.size]
        phrase = " ".join(matched_tokens)

        snippet_a = _build_snippet(tokens_a, b.a, b.a + b.size, phrase)
        snippet_b = _build_snippet(tokens_b, b.b, b.b + b.size, phrase)

        phrases_found.append({
            "phrase": phrase,
            "word_count": b.size,
            "count_a": 1,
            "count_b": 1,
            "snippet_a": snippet_a,
            "snippet_b": snippet_b,
            "context_a": snippet_a,
            "context_b": snippet_b,
        })

        if len(phrases_found) >= max_phrases:
            break

    return phrases_found