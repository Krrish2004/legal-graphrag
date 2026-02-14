"""Step 11: Cross-encoder reranking with BGE-reranker-v2-m3.

Takes top-200 candidates from BM25+semantic+graph retrieval,
scores each (query, doc) pair with a cross-encoder, and reranks.

Run: python step11_reranker.py
"""

import sys

import pandas as pd

from config import (
    MODELS_DIR, BGE_RERANKER_MODEL,
    RERANKER_BATCH_SIZE, RERANKER_THRESHOLD,
)
from utils import timed, clear_gpu, get_device


class Reranker:
    """Cross-encoder reranker using BGE-reranker-v2-m3."""

    def __init__(self, device: str = "auto"):
        self.model = None
        self.device = device

    def load(self):
        """Load the reranker model."""
        from sentence_transformers import CrossEncoder

        model_path = MODELS_DIR / "bge-reranker-v2-m3"
        if model_path.exists() and any(model_path.iterdir()):
            path = str(model_path)
        else:
            path = BGE_RERANKER_MODEL

        print(f"Loading reranker from {path}...")
        import torch
        device_arg = get_device() if self.device == "auto" else self.device
        self.model = CrossEncoder(path, device=str(device_arg))
        self.model.model.half()  # fp16 for lower VRAM usage
        print("  Reranker loaded.")

    def unload(self):
        """Unload model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
            clear_gpu()

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, str, float]],
        batch_size: int = RERANKER_BATCH_SIZE,
    ) -> list[tuple[int, str, float]]:
        """Rerank candidates with cross-encoder scores.

        Args:
            query: The query string.
            candidates: List of (doc_id, doc_text, initial_score) tuples.
            batch_size: Batch size for scoring.

        Returns:
            Reranked list of (doc_id, doc_text, reranker_score) tuples.
        """
        if self.model is None:
            self.load()

        if not candidates:
            return []

        # Build query-document pairs
        pairs = [(query, text) for _, text, _ in candidates]

        # Score in batches
        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        # Combine with original data
        reranked = []
        for (doc_id, text, _), score in zip(candidates, scores):
            reranked.append((doc_id, text, float(score)))

        # Sort by reranker score (descending)
        reranked.sort(key=lambda x: -x[2])
        return reranked


@timed
def test_reranker():
    """Test the reranker with a simple example."""
    reranker = Reranker()
    reranker.load()

    query = "What is the legal basis for data protection in Switzerland?"
    candidates = [
        (0, "Art. 13 BV schützt die Privatsphäre und den Datenschutz.", 0.5),
        (1, "Das Bundesgericht hat in BGE 140 II 194 entschieden.", 0.3),
        (2, "Der Vertrag wurde am 1. Januar 2020 geschlossen.", 0.1),
    ]

    reranked = reranker.rerank(query, candidates)
    print("\nReranking results:")
    for doc_id, text, score in reranked:
        print(f"  Score={score:.4f}: {text[:80]}")

    reranker.unload()
    print("\nReranker test complete.")


def main():
    print("=" * 70)
    print("  Step 11: Cross-Encoder Reranker")
    print("=" * 70)
    test_reranker()


if __name__ == "__main__":
    main()
