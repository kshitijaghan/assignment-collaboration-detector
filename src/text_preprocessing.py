"""
text_preprocessing.py

Provides clean, explainable text preprocessing utilities:
- Text normalization (case folding, whitespace normalization, unicode normalization, punctuation normalization).
- Word tokenization and n-gram extraction.
- Text statistics (word count, sentence count, char count).
"""

import re
import unicodedata
from typing import List, Tuple


def normalize_text(text: str, remove_punctuation: bool = False) -> str:
    """
    Normalizes text for consistent comparison:
    1. Unicode NFKC normalization (replaces odd quotes, dashes, non-breaking spaces).
    2. Lowercasing.
    3. Standardizes apostrophes and quotation marks.
    4. Replaces newlines, tabs, and multiple spaces with a single space.
    5. Optionally strips punctuation while keeping alphanumeric tokens.
    """
    if not text:
        return ""

    # NFKC normalizes special unicode characters
    norm = unicodedata.normalize("NFKC", text)

    # Standardize curly quotes and dashes
    norm = norm.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    norm = norm.replace("–", "-").replace("—", "-")

    # Lowercase
    norm = norm.lower()

    if remove_punctuation:
        # Keep word characters, spaces, and hyphens between letters
        norm = re.sub(r"[^\w\s-]", " ", norm)
        # Remove standalone hyphens
        norm = re.sub(r"(?<!\w)-|-(?!\w)", " ", norm)

    # Collapse multiple whitespace characters into a single space
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def tokenize_words(text: str, min_length: int = 1) -> List[str]:
    """
    Splits normalized text into word tokens using a regex pattern.
    Preserves alphanumeric words and internal hyphens/apostrophes (e.g. "pre-processing", "student's").
    """
    normalized = normalize_text(text, remove_punctuation=False)
    # Match words that may include internal apostrophes or hyphens
    tokens = re.findall(r"\b[a-zA-Z0-9]+(?:['-_][a-zA-Z0-9]+)*\b", normalized)
    if min_length > 1:
        tokens = [t for t in tokens if len(t) >= min_length]
    return tokens


def split_sentences(text: str) -> List[str]:
    """
    Splits text into sentences using common punctuation boundaries (. ! ? \n).
    Preserves meaningful sentences while stripping empty ones.
    """
    if not text:
        return []
    # Split on sentence ending punctuation followed by whitespace or linebreaks
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    return sentences


def get_ngrams(tokens: List[str], n: int) -> List[str]:
    """
    Generates n-grams (contiguous sequences of n tokens) joined by a single space.
    """
    if len(tokens) < n or n < 1:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def get_text_statistics(text: str) -> dict:
    """
    Computes basic descriptive statistics for a document.
    """
    words = tokenize_words(text)
    sentences = split_sentences(text)
    chars = len(text)
    chars_no_spaces = len(re.sub(r"\s+", "", text))

    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "char_count": chars,
        "char_count_no_spaces": chars_no_spaces,
        "avg_words_per_sentence": round(len(words) / max(len(sentences), 1), 2),
    }
