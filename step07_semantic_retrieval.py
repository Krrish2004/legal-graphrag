"""Step 07: Semantic retrieval with BGE-M3 + BM25 RRF fusion.

Evaluates on val.csv and tunes RRF k parameter.

Run: python step07_semantic_retrieval.py
"""

import sys
from collections import defaultdict

import faiss
import numpy as np
import pandas as pd

from config import (
    CORPUS_PARQUET, BM25_INDEX_DIR, FAISS_INDEX_DIR, MODELS_DIR,
    VAL_CSV, TRAIN_CSV, PROJECT_DIR,
    SEMANTIC_TOP_K, BM25_TOP_K, RRF_K, BGE_M3_MODEL,
)
from evaluation import evaluate_predictions
from utils import timed, clear_gpu, get_device

try:
    import bm25s
except ImportError:
    print("Missing bm25s. Install: pip install bm25s")
    sys.exit(1)

from step03_bm25_index import GermanTokenizer


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[int, float]]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        result_lists: List of ranked lists, each containing (doc_id, score) tuples.
        k: RRF constant (higher = more equal weighting).

    Returns:
        Fused ranked list of (doc_id, rrf_score) tuples.
    """
    scores = defaultdict(float)
    for result_list in result_lists:
        for rank, (doc_id, _score) in enumerate(result_list):
            scores[doc_id] += 1.0 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: -x[1])


def get_model_path() -> str:
    """Get BGE-M3 model path."""
    local = MODELS_DIR / "bge-m3"
    if local.exists() and any(local.iterdir()):
        return str(local)
    return BGE_M3_MODEL


@timed
def run_semantic_retrieval():
    """Run semantic + BM25 RRF retrieval and evaluate."""
    # Load corpus
    print("Loading corpus...")
    corpus = pd.read_parquet(CORPUS_PARQUET)
    print(f"  {len(corpus):,} documents")

    # Load FAISS index
    print("Loading FAISS index...")
    index = faiss.read_index(str(FAISS_INDEX_DIR / "index.faiss"))
    doc_ids = np.load(FAISS_INDEX_DIR / "doc_ids.npy")
    print(f"  {index.ntotal:,} vectors")

    # Load BM25
    print("Loading BM25 index...")
    bm25_retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)
    tokenizer = GermanTokenizer()

    # Load embedding model for query encoding
    print("Loading BGE-M3 for query encoding...")
    from sentence_transformers import SentenceTransformer
    embed_model = SentenceTransformer(get_model_path())
    embed_model.max_seq_length = 512
    device = get_device()
    if device.type == "cuda":
        embed_model = embed_model.to(device)

    # Load evaluation data
    eval_path = VAL_CSV if VAL_CSV.exists() else TRAIN_CSV
    if not eval_path.exists():
        print(f"  *** No evaluation data found ***")
        return

    print(f"Loading evaluation data from {eval_path.name}...")
    eval_df = pd.read_csv(eval_path)

    q_col = next((c for c in ["query", "question", "text"] if c in eval_df.columns), None)
    id_col = next((c for c in ["query_id", "question_id", "id", "qid"] if c in eval_df.columns), None)
    if q_col is None:
        print(f"  Cannot find question column: {eval_df.columns.tolist()}")
        return
    if id_col is None:
        eval_df["query_id"] = eval_df.index.astype(str)
        id_col = "query_id"

    # Try different RRF k values
    rrf_k_values = [20, 40, 60, 80, 100]
    best_f1 = 0
    best_rrf_k = RRF_K

    # Pre-compute all retrieval results
    print("\nRunning retrieval for all queries...")
    query_results = {}

    for _, row in eval_df.iterrows():
        qid = str(row[id_col])
        query = row[q_col]

        # BM25 retrieval
        query_tokens = bm25s.tokenize(
            [" ".join(tokenizer.tokenize(query))],
            stopwords=None,
            stemmer=None,
        )
        bm25_results_arr, bm25_scores_arr = bm25_retriever.retrieve(
            query_tokens, k=BM25_TOP_K
        )
        bm25_ranked = [
            (int(idx), float(score))
            for idx, score in zip(bm25_results_arr[0], bm25_scores_arr[0])
            if score > 0
        ]

        # Semantic retrieval
        query_emb = embed_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        sem_scores, sem_indices = index.search(query_emb, SEMANTIC_TOP_K)
        semantic_ranked = [
            (int(idx), float(score))
            for idx, score in zip(sem_indices[0], sem_scores[0])
            if score > 0
        ]

        query_results[qid] = {
            "bm25": bm25_ranked,
            "semantic": semantic_ranked,
        }

    # Clean up model
    del embed_model
    clear_gpu()

    # Evaluate with different RRF k values
    for rrf_k in rrf_k_values:
        print(f"\n--- RRF k={rrf_k} ---")
        predictions = {}

        for qid, results in query_results.items():
            fused = reciprocal_rank_fusion(
                [results["bm25"], results["semantic"]],
                k=rrf_k,
            )

            # Top N citations
            retrieved_citations = set()
            for doc_idx, rrf_score in fused[:50]:
                if 0 <= doc_idx < len(corpus):
                    retrieved_citations.add(corpus.iloc[doc_idx]["citation"])
            predictions[qid] = retrieved_citations

        f1 = evaluate_predictions(predictions, str(eval_path), verbose=False)
        print(f"  Macro F1 (RRF k={rrf_k}): {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_rrf_k = rrf_k

    # Detailed evaluation with best RRF k
    print(f"\n{'='*50}")
    print(f"  Best: RRF k={best_rrf_k}, Macro F1={best_f1:.4f}")
    print(f"{'='*50}")

    print(f"\nDetailed breakdown (RRF k={best_rrf_k}):")
    predictions = {}
    for qid, results in query_results.items():
        fused = reciprocal_rank_fusion(
            [results["bm25"], results["semantic"]],
            k=best_rrf_k,
        )
        retrieved_citations = set()
        for doc_idx, rrf_score in fused[:50]:
            if 0 <= doc_idx < len(corpus):
                retrieved_citations.add(corpus.iloc[doc_idx]["citation"])
        predictions[qid] = retrieved_citations

    evaluate_predictions(predictions, str(eval_path), verbose=True)


def main():
    print("=" * 70)
    print("  Step 07: Semantic + BM25 RRF Retrieval")
    print("=" * 70)
    run_semantic_retrieval()


if __name__ == "__main__":
    main()
