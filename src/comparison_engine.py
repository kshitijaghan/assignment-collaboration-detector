"""
comparison_engine.py

Core orchestration engine for comparing two student assignment submissions.
Coordinates:
- Document parsing (TXT, PDF, DOCX)
- Text preprocessing and normalization
- Lexical similarity calculation (TF-IDF cosine similarity, token overlap)
- Shared phrase identification with configurable length
- Optional semantic embedding comparison
- Model assessment via trained scikit-learn classifier (if available)
- Clear separation between calculated similarity metrics and ML classification
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional, Union
import joblib

from src.document_parser import DocumentParsingError, extract_text
from src.lexical_features import (
    calculate_tfidf_similarity,
    calculate_token_overlap,
    find_shared_phrases,
)
from src.semantic_features import get_semantic_similarity
from src.text_preprocessing import get_text_statistics
from src.train_model import extract_pairwise_features, FEATURE_NAMES


ETHICAL_DISCLAIMER = (
    "NOTICE: Similarity scores and model assessments are exploratory indicators for "
    "contextual human review, NOT proof of plagiarism, misconduct, or intentional copying. "
    "Independent students may share vocabulary due to common assignment questions, standard "
    "textbook definitions, boilerplate instructions, or shared citation requirements. "
    "A human educator must review all matching evidence in context."
)


def generate_result_explanation(
    lexical_pct: float,
    jaccard_pct: float,
    shared_phrases: List[Dict],
    model_pred: Optional[int] = None,
    model_prob_pct: Optional[float] = None,
    containment_pct: Optional[float] = None,
    word_count_a: Optional[int] = None,
    word_count_b: Optional[int] = None,
    filename_a: str = "Assignment A",
    filename_b: str = "Assignment B",
) -> str:
    """
    Generates a plain-English explanation built dynamically from the dominant features.
    Never uses 'plagiarism' or 'cheating'.
    """
    phrase_count = len(shared_phrases)
    longest_span = max([p["word_count"] for p in shared_phrases], default=0)

    # Document length ratio check
    ratio = 1.0
    longer_name = filename_b
    shorter_name = filename_a
    longer_len = word_count_b or 0
    shorter_len = word_count_a or 0
    if word_count_a is not None and word_count_b is not None:
        if word_count_a >= word_count_b:
            longer_len, shorter_len = word_count_a, word_count_b
            longer_name, shorter_name = filename_a, filename_b
        else:
            longer_len, shorter_len = word_count_b, word_count_a
            longer_name, shorter_name = filename_b, filename_a
        ratio = (longer_len / shorter_len) if shorter_len > 0 else 1.0

    cont_str = f"{containment_pct:.1f}%" if containment_pct is not None else f"{jaccard_pct:.1f}%"

    # Branch 1: Model disagreement with lexical overlap
    if model_prob_pct is not None:
        if model_prob_pct >= 65.0 and lexical_pct < 35.0:
            return (
                f"The classifier leans toward reuse ({model_prob_pct:.1f}% probability), but the wording overlap is low "
                f"({lexical_pct}% TF-IDF, {jaccard_pct}% shared vocabulary) — this may be a paraphrase. Treat with caution."
            )
        if model_prob_pct < 40.0 and lexical_pct >= 60.0:
            return (
                f"The classifier estimates a low reuse likelihood ({model_prob_pct:.1f}%), despite moderate wording overlap "
                f"({lexical_pct}% TF-IDF and {jaccard_pct}% shared vocabulary) — this often happens when matching text consists of common instructions or standard definitions."
            )

    # Branch 2: One document much longer than the other
    if ratio >= 2.0 and shorter_len >= 8:
        clean_longer = longer_name.replace(".txt", "").replace(".pdf", "").replace(".docx", "")
        clean_shorter = shorter_name.replace(".txt", "").replace(".pdf", "").replace(".docx", "")
        return (
            f"Assignment {clean_longer} is {ratio:.1f}x longer than Assignment {clean_shorter} ({longer_len} words vs. {shorter_len} words). "
            f"Overlap is measured against the shorter document to avoid inflating the score: containment is {cont_str}, "
            f"with {phrase_count} shared passage{'s' if phrase_count != 1 else ''} (longest: {longest_span} words) and {jaccard_pct}% overall vocabulary overlap."
        )

    # Branch 3: Near-identical wording throughout
    if lexical_pct >= 85.0 or (lexical_pct >= 75.0 and jaccard_pct >= 70.0):
        return (
            f"Both documents use almost the same wording throughout. The longest shared passage is {longest_span} words long. "
            f"{jaccard_pct}% of the vocabulary is shared (Jaccard), and the TF-IDF weighted overlap is {lexical_pct}%. "
            f"If both assignments were required to follow a shared template or cite standard textbook definitions, that could explain the similarity."
        )

    # Branch 4: Partial overlap (shared continuous passage)
    if longest_span >= 12 or (lexical_pct >= 35.0 and longest_span >= 8):
        passage_desc = f"one continuous passage of {longest_span} words" if phrase_count == 1 else f"{phrase_count} continuous passages (the longest is {longest_span} words)"
        return (
            f"The documents share {passage_desc}, but their introductions and conclusions are written differently. "
            f"Wording overlap is {lexical_pct}% with {jaccard_pct}% vocabulary overlap and {cont_str} containment."
        )

    # Branch 5: Independent, same topic
    phrase_desc = f"no passage longer than {longest_span} words is shared" if longest_span > 0 else "no passage longer than 4 words is shared"
    return (
        f"Both documents discuss the same topic but use different wording. Only {jaccard_pct}% of the vocabulary overlaps "
        f"({lexical_pct}% TF-IDF overlap) and {phrase_desc}. This pattern is consistent with independent drafting."
    )


class ComparisonEngine:
    """
    Comparison Engine that processes document pairs, extracts lexical and
    semantic features, and runs safe model inferences if a fitted pipeline is available.
    """

    def __init__(self, model_path: Optional[str] = None, metrics_path: Optional[str] = None):
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.model = None
        self.evaluation_metrics = None
        self._load_model_artifacts()

    def _load_model_artifacts(self):
        """Loads fitted model and evaluation metrics if present on disk."""
        if self.model_path and os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
            except Exception:
                self.model = None

        if self.metrics_path and os.path.exists(self.metrics_path):
            try:
                with open(self.metrics_path, "r") as f:
                    self.evaluation_metrics = json.load(f)
            except Exception:
                self.evaluation_metrics = None

    def compare_documents(
        self,
        file_a_source: Union[str, bytes, object],
        file_b_source: Union[str, bytes, object],
        filename_a: str = "Assignment_A.txt",
        filename_b: str = "Assignment_B.txt",
        min_phrase_words: int = 4,
        max_phrases: int = 25,
    ) -> Dict[str, Any]:
        """
        Extracts, normalizes, compares, and evaluates two assignment documents.
        Returns a structured dictionary ready for frontend display and report export.
        """
        if filename_a and "." not in filename_a:
            filename_a = f"{filename_a}.txt"
        if filename_b and "." not in filename_b:
            filename_b = f"{filename_b}.txt"

        # Step 1: Document extraction
        text_a = extract_text(file_a_source, filename_a)
        text_b = extract_text(file_b_source, filename_b)

        # Step 2: Document statistics
        stats_a = get_text_statistics(text_a)
        stats_b = get_text_statistics(text_b)

        # Step 3: Lexical similarity
        tfidf_sim = calculate_tfidf_similarity(text_a, text_b)
        token_metrics = calculate_token_overlap(text_a, text_b)

        # Step 4: Shared continuous phrases
        shared_phrases = find_shared_phrases(
            text_a,
            text_b,
            min_words=min_phrase_words,
            max_phrases=max_phrases,
        )

        # Step 5: Optional semantic comparison
        semantic_info = get_semantic_similarity(text_a, text_b)

        # Step 6: Model assessment (strictly separate from calculated scores)
        model_assessment = self._assess_with_model(text_a, text_b)

        lex_pct = round(tfidf_sim * 100, 2)
        jaccard_pct = round(token_metrics["jaccard_similarity"] * 100, 2)
        containment_pct = round(token_metrics["overlap_coefficient"] * 100, 2)

        shorter_len = min(stats_a["word_count"], stats_b["word_count"])
        longer_len = max(stats_a["word_count"], stats_b["word_count"])
        doc_length_ratio = round((longer_len / shorter_len), 2) if shorter_len > 0 else 1.0
        longest_phrase_words = max([p["word_count"] for p in shared_phrases], default=0)

        # Step 7: Plain-English explanation
        plain_explanation = generate_result_explanation(
            lexical_pct=lex_pct,
            jaccard_pct=jaccard_pct,
            containment_pct=containment_pct,
            shared_phrases=shared_phrases,
            word_count_a=stats_a["word_count"],
            word_count_b=stats_b["word_count"],
            model_pred=model_assessment.get("prediction"),
            model_prob_pct=model_assessment.get("probability_pct"),
            filename_a=filename_a,
            filename_b=filename_b,
        )

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        result = {
            "timestamp": now_iso,
            "filename_a": filename_a,
            "filename_b": filename_b,
            "stats_a": stats_a,
            "stats_b": stats_b,
            "doc_length_ratio": doc_length_ratio,
            "longest_shared_phrase_words": longest_phrase_words,
            "text_a_preview": text_a[:400] + ("..." if len(text_a) > 400 else ""),
            "text_b_preview": text_b[:400] + ("..." if len(text_b) > 400 else ""),
            "_full_text_a": text_a,
            "_full_text_b": text_b,
            "lexical_similarity": {
                "tfidf_cosine_pct": lex_pct,
                "tfidf_cosine_raw": round(tfidf_sim, 4),
                "jaccard_token_overlap_pct": jaccard_pct,
                "jaccard_raw": round(token_metrics["jaccard_similarity"], 4),
                "overlap_coefficient_pct": containment_pct,
                "coverage_a_pct": round(token_metrics["coverage_a"] * 100, 2),
                "coverage_b_pct": round(token_metrics["coverage_b"] * 100, 2),
                "shared_unique_tokens": token_metrics["shared_unique_tokens"],
                "unique_tokens_a": token_metrics["unique_tokens_a"],
                "unique_tokens_b": token_metrics["unique_tokens_b"],
            },
            "semantic_similarity": semantic_info,
            "shared_phrases": shared_phrases,
            "shared_phrase_count": len(shared_phrases),
            "min_phrase_words_config": min_phrase_words,
            "model_assessment": model_assessment,
            "plain_explanation": plain_explanation,
            "disclaimer": ETHICAL_DISCLAIMER,
        }

        return result

    def _assess_with_model(self, text_a: str, text_b: str) -> Dict[str, Any]:
        """
        Executes fitted classifier inference if available.
        Never fabricates predictions when the model is absent.
        Exposes the raw 7-dimensional feature vector so the UI can display
        exactly which signals drove the prediction.
        """
        if self.model is None:
            return {
                "is_available": False,
                "prediction": None,
                "assessment_label": "Classifier Not Available",
                "probability": None,
                "confidence_note": (
                    "No trained classifier is currently loaded. Lexical similarity and "
                    "phrase matching are fully active."
                ),
                "evaluation_metrics": None,
                "feature_vector": None,
                "feature_names": FEATURE_NAMES,
            }

        try:
            feature_array = extract_pairwise_features(text_a, text_b).reshape(1, -1)
            pred = int(self.model.predict(feature_array)[0])
            prob = float(self.model.predict_proba(feature_array)[0][1])

            label = (
                "Elevated Similarity Pattern"
                if pred == 1
                else "Consistent with Independent Submission"
            )

            note = (
                f"Model estimated a {prob:.1%} similarity alignment score based on all 7 "
                "pairwise features (wording overlap, shared vocabulary, containment, "
                "shared passages, character n-grams, and length ratio). "
                "This is a pattern indicator for review, not proof of misconduct."
            )

            raw_features = {
                name: float(val)
                for name, val in zip(FEATURE_NAMES, feature_array[0])
            }

            return {
                "is_available": True,
                "prediction": pred,
                "assessment_label": label,
                "probability": round(prob, 4),
                "probability_pct": round(prob * 100, 2),
                "confidence_note": note,
                "evaluation_metrics": self.evaluation_metrics,
                "feature_vector": raw_features,
                "feature_names": FEATURE_NAMES,
            }
        except Exception as e:
            return {
                "is_available": False,
                "prediction": None,
                "assessment_label": "Inference Error",
                "probability": None,
                "confidence_note": f"Error evaluating baseline model: {str(e)}",
                "evaluation_metrics": self.evaluation_metrics,
                "feature_vector": None,
                "feature_names": FEATURE_NAMES,
            }