"""
semantic_features.py

Handles optional semantic comparison using sentence embedding models.
In accordance with design requirements:
- Semantic comparison is strictly optional and decoupled from lexical comparison.
- Never fabricates scores or displays placeholder predictions as real results.
- Returns clear availability flags and descriptive status messages.
"""

from typing import Dict, Optional
import numpy as np


class SemanticSimilarityEngine:
    """
    Manages optional semantic embedding-based similarity calculation.
    Uses lazy loading to avoid slowing down startup or hanging on systems
    without pre-downloaded weights.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._load_attempted = False
        self._load_error: Optional[str] = None

    def _try_load_model(self):
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer
            # Load with local-first or safe fallback
            self._model = SentenceTransformer(self.model_name)
        except Exception as e:
            self._model = None
            self._load_error = (
                f"SentenceTransformer ('{self.model_name}') is unavailable: {str(e)}. "
                "Semantic comparison is optional and disabled."
            )

    @property
    def is_available(self) -> bool:
        """Checks if the neural embedding model is loaded and ready."""
        return self._model is not None

    def compute_similarity(self, text_a: str, text_b: str) -> Dict:
        """
        Computes cosine similarity between sentence embeddings of text_a and text_b
        only if a valid model is available.

        Returns:
            dict containing:
            - is_available (bool): True only if genuine neural embeddings were computed.
            - score (Optional[float]): Cosine similarity between 0.0 and 1.0, or None.
            - model_name (Optional[str]): Name of model used, or None.
            - message (str): Explanation of status.
        """
        if not text_a.strip() or not text_b.strip():
            return {
                "is_available": False,
                "score": None,
                "model_name": None,
                "message": "One or both texts are empty.",
            }

        if not self._model:
            # We do NOT attempt slow unprompted network downloads during standard comparison
            return {
                "is_available": False,
                "score": None,
                "model_name": None,
                "message": (
                    "Optional neural semantic model is not loaded. "
                    "Lexical similarity (TF-IDF and Token Overlap) is fully active."
                ),
            }

        try:
            embeddings = self._model.encode([text_a, text_b], convert_to_numpy=True)
            vec_a = embeddings[0]
            vec_b = embeddings[1]

            norm_a = np.linalg.norm(vec_a)
            norm_b = np.linalg.norm(vec_b)

            if norm_a == 0 or norm_b == 0:
                sim = 0.0
            else:
                sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

            sim = float(np.clip(sim, 0.0, 1.0))
            return {
                "is_available": True,
                "score": sim,
                "model_name": self.model_name,
                "message": f"Calculated using {self.model_name} neural sentence embeddings.",
            }
        except Exception as e:
            return {
                "is_available": False,
                "score": None,
                "model_name": None,
                "message": f"Semantic embedding calculation failed: {str(e)}",
            }


# Module-level instance
_semantic_engine = SemanticSimilarityEngine()


def get_semantic_similarity(text_a: str, text_b: str) -> Dict:
    """Convenience helper to query semantic similarity."""
    return _semantic_engine.compute_similarity(text_a, text_b)
