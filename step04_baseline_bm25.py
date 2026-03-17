"""Step 04: BM25-only baseline retrieval, evaluated on val.csv.

Tries multiple top_k values and reports best Macro F1.
Also produces a valid submission-format CSV.

Run: python step04_baseline_bm25.py
"""

import sys

import pandas as pd
import numpy as np

from config import (
    CORPUS_PARQUET, BM25_INDEX_DIR, VAL_CSV, TRAIN_CSV,
    BM25_TOP_K, PROJECT_DIR,
)
from evaluation import evaluate_predictions, load_ground_truth
from utils import timed

try:
    import bm25s
except ImportError:
    print("Missing bm25s. Install: pip install bm25s")
    sys.exit(1)

from step03_bm25_index import GermanTokenizer


@timed
def run_bm25_baseline():
    """Run BM25 baseline and evaluate."""
    # Load corpus
    print("Loading corpus...")
    corpus = pd.read_parquet(CORPUS_PARQUET)
    print(f"  {len(corpus):,} documents")

    # Load BM25 index
    print("Loading BM25 index...")
    retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)

    # Load validation data
    eval_path = VAL_CSV if VAL_CSV.exists() else TRAIN_CSV
    if not eval_path.exists():
        print(f"  *** Neither val.csv nor train.csv found. ***")
        print(f"  Download from Kaggle and place in {PROJECT_DIR}")
        return

    print(f"Loading evaluation data from {eval_path.name}...")
    eval_df = pd.read_csv(eval_path)
    print(f"  {len(eval_df)} queries")

    # Detect column names
    q_col = None
    for c in ["question", "query", "text"]:
        if c in eval_df.columns:
            q_col = c
            break
    if q_col is None:
        print(f"  Cannot find question column. Columns: {eval_df.columns.tolist()}")
        return

    id_col = None
    for c in ["query_id", "question_id", "id", "qid"]:
        if c in eval_df.columns:
            id_col = c
            break
    if id_col is None:
        eval_df["query_id"] = eval_df.index.astype(str)
        id_col = "query_id"

    tokenizer = GermanTokenizer()

    # Try multiple top_k values
    top_k_values = [5, 10, 20, 50, 100]
    best_f1 = 0
    best_k = 0

    for top_k in top_k_values:
        print(f"\n--- BM25 top_k={top_k} ---")
        predictions = {}

        for _, row in eval_df.iterrows():
            qid = str(row[id_col])
            query = row[q_col]

            # Tokenize query (EN query on DE corpus — cross-lingual BM25)
            query_tokens = bm25s.tokenize(
                [" ".join(tokenizer.tokenize(query))],
                stopwords=None,
                stemmer=None,
            )

            results, scores = retriever.retrieve(query_tokens, k=top_k)
            doc_indices = results[0].tolist()
            doc_scores = scores[0].tolist()

            # Get citations for retrieved docs
            retrieved_citations = set()
            for idx, score in zip(doc_indices, doc_scores):
                if score > 0 and 0 <= idx < len(corpus):
                    retrieved_citations.add(corpus.iloc[idx]["citation"])

            predictions[qid] = retrieved_citations

        # Evaluate
        f1 = evaluate_predictions(predictions, str(eval_path), verbose=(top_k == 20))
        print(f"  Macro F1 (top_k={top_k}): {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_k = top_k

    print(f"\n{'='*50}")
    print(f"  Best: top_k={best_k}, Macro F1={best_f1:.4f}")
    print(f"{'='*50}")

    # Save submission with best k
    print(f"\nGenerating submission with top_k={best_k}...")
    save_submission(eval_df, q_col, id_col, retriever, corpus, tokenizer, best_k)


def save_submission(
    eval_df, q_col, id_col, retriever, corpus, tokenizer, top_k
):
    """Save a submission-format CSV."""
    rows = []
    for _, row in eval_df.iterrows():
        qid = str(row[id_col])
        query = row[q_col]

        query_tokens = bm25s.tokenize(
            [" ".join(tokenizer.tokenize(query))],
            stopwords=None,
            stemmer=None,
        )
        results, scores = retriever.retrieve(query_tokens, k=top_k)
        doc_indices = results[0].tolist()
        doc_scores = scores[0].tolist()

        citations = []
        for idx, score in zip(doc_indices, doc_scores):
            if score > 0 and 0 <= idx < len(corpus):
                citations.append(corpus.iloc[idx]["citation"])

        rows.append({
            "query_id": qid,
            "predicted_citations": ";".join(sorted(set(citations))),
        })

    out_path = PROJECT_DIR / "submission_bm25_baseline.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")


def main():
    print("=" * 70)
    print("  Step 04: BM25 Baseline Retrieval")
    print("=" * 70)
    run_bm25_baseline()


if __name__ == "__main__":
    main()
