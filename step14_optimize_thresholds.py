"""Step 14: Threshold and parameter optimization on train+val.

Grid search over key parameters:
- RRF k
- Reranker threshold
- LLM verification threshold
- Top-K for final output
- Citation count estimation

Run: python step14_optimize_thresholds.py
"""

import itertools
import json
import pickle
import sys
from collections import defaultdict

import faiss
import numpy as np
import pandas as pd

from config import (
    CORPUS_PARQUET, BM25_INDEX_DIR, FAISS_INDEX_DIR, MODELS_DIR,
    CITATION_GRAPH_PICKLE, COMMUNITY_ASSIGNMENTS_JSON,
    VAL_CSV, TRAIN_CSV, PROJECT_DIR,
    SEMANTIC_TOP_K, BM25_TOP_K, RRF_K, BGE_M3_MODEL,
)
from evaluation import evaluate_predictions, compute_f1, load_ground_truth
from step03_bm25_index import GermanTokenizer
from step07_semantic_retrieval import reciprocal_rank_fusion
from step10_graph_retrieval import GraphRetriever
from utils import timed, clear_gpu, get_device, parse_ground_truth_citations

try:
    import bm25s
except ImportError:
    sys.exit("Missing bm25s")


@timed
def optimize_retrieval_params():
    """Grid search over retrieval parameters."""
    # Load all data
    print("Loading corpus and indices...")
    corpus = pd.read_parquet(CORPUS_PARQUET)
    bm25_retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)
    tokenizer = GermanTokenizer()

    has_faiss = (FAISS_INDEX_DIR / "index.faiss").exists()
    faiss_index = None
    embed_model = None

    if has_faiss:
        faiss_index = faiss.read_index(str(FAISS_INDEX_DIR / "index.faiss"))

    has_graph = CITATION_GRAPH_PICKLE.exists()
    graph_retriever = None

    if has_graph:
        with open(CITATION_GRAPH_PICKLE, "rb") as f:
            graph_data = pickle.load(f)
        with open(COMMUNITY_ASSIGNMENTS_JSON, "r") as f:
            community_data = json.load(f)
        graph_retriever = GraphRetriever(graph_data, community_data, corpus)

    # Load eval data
    eval_path = VAL_CSV if VAL_CSV.exists() else TRAIN_CSV
    if not eval_path.exists():
        print("  *** No evaluation data found ***")
        return

    eval_df = pd.read_csv(eval_path)
    gt = load_ground_truth(str(eval_path))

    q_col = next((c for c in ["query", "question", "text"] if c in eval_df.columns), None)
    id_col = next((c for c in ["query_id", "question_id", "id", "qid"] if c in eval_df.columns), None)
    if q_col is None:
        return
    if id_col is None:
        eval_df["query_id"] = eval_df.index.astype(str)
        id_col = "query_id"

    # Pre-compute retrieval results for all queries
    print("\nPre-computing retrieval results...")
    query_results = {}

    if has_faiss:
        from sentence_transformers import SentenceTransformer
        model_path = str(MODELS_DIR / "bge-m3") if (MODELS_DIR / "bge-m3").exists() else BGE_M3_MODEL
        embed_model = SentenceTransformer(model_path)
        embed_model.max_seq_length = 512
        device = get_device()
        if device.type == "cuda":
            embed_model = embed_model.to(device)

    for _, row in eval_df.iterrows():
        qid = str(row[id_col])
        query = row[q_col]

        # BM25
        tokens = tokenizer.tokenize(query)
        if tokens:
            qt = bm25s.tokenize([" ".join(tokens)], stopwords=None, stemmer=None)
            bm25_r, bm25_s = bm25_retriever.retrieve(qt, k=BM25_TOP_K)
            bm25_ranked = [(int(i), float(s)) for i, s in zip(bm25_r[0], bm25_s[0]) if s > 0]
        else:
            bm25_ranked = []

        # Semantic
        semantic_ranked = []
        if has_faiss and embed_model is not None:
            qe = embed_model.encode([query], normalize_embeddings=True).astype(np.float32)
            ss, si = faiss_index.search(qe, SEMANTIC_TOP_K)
            semantic_ranked = [(int(i), float(s)) for i, s in zip(si[0], ss[0]) if s > 0]

        # Graph
        ppr_ranked = []
        community_ranked = []
        co_cite_ranked = []
        if graph_retriever:
            seeds = [d for d, _ in (bm25_ranked + semantic_ranked)[:40]]
            seeds = list(dict.fromkeys(seeds))[:20]
            ppr_ranked = graph_retriever.personalized_pagerank(seeds)
            community_ranked = graph_retriever.community_expansion(seeds)
            co_cite_ranked = graph_retriever.co_citation_boost(seeds)

        query_results[qid] = {
            "bm25": bm25_ranked,
            "semantic": semantic_ranked,
            "ppr": ppr_ranked,
            "community": community_ranked,
            "co_citation": co_cite_ranked,
        }

    if embed_model is not None:
        del embed_model
        clear_gpu()

    # Grid search
    print("\nGrid search over parameters...")
    rrf_k_values = [20, 40, 60, 80, 100]
    top_n_values = [10, 20, 30, 50, 75, 100]

    # Which signal combinations to try
    signal_combos = [
        ["bm25"],
        ["bm25", "semantic"],
        ["bm25", "semantic", "ppr"],
        ["bm25", "semantic", "ppr", "community"],
        ["bm25", "semantic", "ppr", "community", "co_citation"],
    ]

    best_f1 = 0
    best_config = {}

    for signals in signal_combos:
        signal_name = "+".join(signals)
        for rrf_k in rrf_k_values:
            for top_n in top_n_values:
                predictions = {}
                for qid, results in query_results.items():
                    lists_to_fuse = [results[s] for s in signals if results[s]]
                    if not lists_to_fuse:
                        predictions[qid] = set()
                        continue
                    fused = reciprocal_rank_fusion(lists_to_fuse, k=rrf_k)
                    cites = set()
                    for doc_idx, _ in fused[:top_n]:
                        if 0 <= doc_idx < len(corpus):
                            cites.add(corpus.iloc[doc_idx]["citation"])
                    predictions[qid] = cites

                f1_scores = []
                for qid in gt:
                    pred = predictions.get(qid, set())
                    f1_scores.append(compute_f1(pred, gt[qid]))
                macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0

                if macro_f1 > best_f1:
                    best_f1 = macro_f1
                    best_config = {
                        "signals": signal_name,
                        "rrf_k": rrf_k,
                        "top_n": top_n,
                        "macro_f1": macro_f1,
                    }

    print(f"\n{'='*60}")
    print("  Best Configuration")
    print(f"{'='*60}")
    for k, v in best_config.items():
        print(f"  {k}: {v}")

    # Error analysis with best config
    print(f"\n{'='*60}")
    print("  Error Analysis (Best Config)")
    print(f"{'='*60}")

    signals = best_config["signals"].split("+")
    rrf_k = best_config["rrf_k"]
    top_n = best_config["top_n"]

    for qid in sorted(gt.keys()):
        results = query_results[qid]
        lists_to_fuse = [results[s] for s in signals if results[s]]
        fused = reciprocal_rank_fusion(lists_to_fuse, k=rrf_k) if lists_to_fuse else []
        pred = set()
        for doc_idx, _ in fused[:top_n]:
            if 0 <= doc_idx < len(corpus):
                pred.add(corpus.iloc[doc_idx]["citation"])

        f1 = compute_f1(pred, gt[qid])
        tp = pred & gt[qid]
        fp = pred - gt[qid]
        fn = gt[qid] - pred

        print(f"\n  Q{qid}: F1={f1:.3f}")
        print(f"    TP ({len(tp)}): {list(tp)[:3]}")
        print(f"    FP ({len(fp)}): {list(fp)[:3]}")
        print(f"    FN ({len(fn)}): {list(fn)[:3]}")

    # Save best config
    config_path = PROJECT_DIR / "best_config.json"
    with open(config_path, "w") as f:
        json.dump(best_config, f, indent=2)
    print(f"\nBest config saved to {config_path}")


def main():
    print("=" * 70)
    print("  Step 14: Optimize Thresholds")
    print("=" * 70)
    optimize_retrieval_params()


if __name__ == "__main__":
    main()
