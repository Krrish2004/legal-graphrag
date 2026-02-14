"""Step 03: Build BM25 index over the corpus with German stemming.

Produces: artifacts/bm25_index/ (bm25s index files)

Run: python step03_bm25_index.py
"""

import re
import sys

import numpy as np
import pandas as pd

from config import (
    CORPUS_PARQUET, BM25_INDEX_DIR, GERMAN_STOPWORDS, ARTIFACTS_DIR,
)
from utils import timed

try:
    import bm25s
    import Stemmer as PyStemmer
except ImportError:
    print("Missing packages. Install with:")
    print("  pip install bm25s PyStemmer")
    sys.exit(1)


class GermanTokenizer:
    """Tokenizer for German legal text: lowercase, split, remove stopwords, stem."""

    # Single-char tokens to always discard
    SINGLE_CHAR_STOP = {"a", "b", "c", "d", "e", "f", "i", "s", "u", "z"}

    def __init__(self):
        self.stemmer = PyStemmer.Stemmer("german")
        self.stopwords = GERMAN_STOPWORDS
        # Split on non-alphanumeric (keep umlauts, ß, and hyphens for compounds)
        self.split_pattern = re.compile(r'[^a-zäöüß0-9\-]+')

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a single text."""
        if not isinstance(text, str):
            return []
        tokens = self.split_pattern.split(text.lower())
        # Keep 2-char tokens like "or", "bv" (legal codes); filter single-char noise
        tokens = [
            t for t in tokens
            if t and t not in self.stopwords
            and not (len(t) == 1 and t in self.SINGLE_CHAR_STOP)
        ]
        if tokens:
            tokens = self.stemmer.stemWords(tokens)
        return tokens

    def tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        """Tokenize a batch of texts."""
        return [self.tokenize(t) for t in texts]


@timed
def build_bm25_index():
    """Build BM25 index over the corpus."""
    BM25_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Load corpus
    print("Loading corpus...")
    corpus = pd.read_parquet(CORPUS_PARQUET)
    print(f"  {len(corpus):,} documents")

    texts = corpus["text"].tolist()

    # Tokenize
    print("Tokenizing with German stemmer...")
    tokenizer = GermanTokenizer()

    # Process in batches to show progress
    batch_size = 50_000
    all_tokens = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_tokens = tokenizer.tokenize_batch(batch)
        all_tokens.extend(batch_tokens)
        print(f"  Tokenized {min(i + batch_size, len(texts)):,}/{len(texts):,}")

    # Build BM25 index
    print("Building BM25 index...")
    retriever = bm25s.BM25()
    corpus_tokens = bm25s.tokenize(
        [" ".join(tokens) for tokens in all_tokens],
        stopwords=None,  # already removed
        stemmer=None,    # already stemmed
    )
    retriever.index(corpus_tokens)

    # Save
    print(f"Saving index to {BM25_INDEX_DIR}...")
    retriever.save(str(BM25_INDEX_DIR))

    # Quick sanity check
    print("\nSanity check: searching for 'Bundesgericht'...")
    query_tokens = bm25s.tokenize(
        ["bundesgericht"],
        stopwords=None,
        stemmer=None,
    )
    results, scores = retriever.retrieve(query_tokens, k=5)
    print(f"  Top 5 results (doc indices): {results[0].tolist()}")
    print(f"  Top 5 scores: {scores[0].tolist()}")

    for idx in results[0][:3]:
        print(f"  Doc {idx}: citation='{corpus.iloc[idx]['citation']}'")

    print(f"\nBM25 index built successfully!")
    return retriever


def main():
    print("=" * 70)
    print("  Step 03: Build BM25 Index")
    print("=" * 70)
    build_bm25_index()


if __name__ == "__main__":
    main()
