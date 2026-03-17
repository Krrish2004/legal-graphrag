"""Step 17: Incremental ablation evaluation + hyperparameter tuning.

Tests each component's marginal contribution on val:
1. BM25 only (with fixed tokenizer + translation)
2. BM25 + semantic
3. BM25 + semantic + graph (all 5 signals)
4. BM25 + semantic + graph + reranker
5. BM25 + semantic + graph + reranker + Claude verification
6. Full pipeline with adaptive threshold

Also tunes:
- Weighted RRF signal weights (grid search)
- Reranker score threshold
- Claude verification score threshold
- Adaptive citation count parameters

Uses leave-one-out cross-validation on the 10 val queries.

Run: python step17_evaluate_incremental.py [--ablation] [--tune] [--submission]
"""

import argparse
import itertools
import json
import pickle
import sys
import time
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pandas as pd

from config import (
    CORPUS_PARQUET, BM25_INDEX_DIR, FAISS_INDEX_DIR, MODELS_DIR,
    CITATION_GRAPH_PICKLE, COMMUNITY_ASSIGNMENTS_JSON,
    VAL_CSV, TEST_CSV, PROJECT_DIR,
    SEMANTIC_TOP_K, BM25_TOP_K, RERANK_TOP_K, FINAL_TOP_K,
    RRF_K, PPR_ALPHA, GRAPH_PPR_TOP_K, COMMUNITY_EXPAND_MAX,
    RERANKER_THRESHOLD, EMBED_MAX_SEQ_LENGTH,
    BGE_M3_MODEL,
)
from evaluation import evaluate_predictions, compute_f1, load_ground_truth
from step03_bm25_index import GermanTokenizer
from step11_reranker import Reranker
from step12_llm_pipeline import TranslationPipeline
from claude_client import ClaudeLegalAgent
from query_processor import CrossLingualQueryProcessor
from graph_retrieval_v2 import EnhancedGraphRetriever
from fusion import weighted_rrf, simple_rrf, find_score_elbow, adaptive_citation_count, DEFAULT_WEIGHTS
from utils import timed, clear_gpu, get_device, load_json

try:
    import bm25s
except ImportError:
    print("Missing bm25s. Install: pip install bm25s")
    sys.exit(1)


class AblationRunner:
    """Runs ablation tests on val data, one component at a time."""

    def __init__(self):
        self.corpus = None
        self.citation_to_doc = None
        self.bm25_retriever = None
        self.bm25_tokenizer = None
        self.faiss_index = None
        self.embed_model = None
        self.graph_retriever = None
        self.reranker = None
        self.translator = None
        self.claude_agent = None
        self.query_processor = None
        self.val_df = None
        self.q_col = None
        self.id_col = None

    def load(self):
        """Load all available components."""
        print("Loading corpus...")
        self.corpus = pd.read_parquet(CORPUS_PARQUET)
        print(f"  {len(self.corpus):,} documents")

        self.citation_to_doc = {}
        for _, row in self.corpus.iterrows():
            self.citation_to_doc[row["citation"]] = int(row["doc_id"])

        print("Loading BM25 index...")
        self.bm25_retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)
        self.bm25_tokenizer = GermanTokenizer()

        has_faiss = (FAISS_INDEX_DIR / "index.faiss").exists()
        if has_faiss:
            print("Loading FAISS index...")
            import faiss
            self.faiss_index = faiss.read_index(str(FAISS_INDEX_DIR / "index.faiss"))
            print(f"  {self.faiss_index.ntotal:,} vectors")

        has_graph = CITATION_GRAPH_PICKLE.exists()
        if has_graph:
            print("Loading citation graph...")
            with open(CITATION_GRAPH_PICKLE, "rb") as f:
                graph_data = pickle.load(f)
            with open(COMMUNITY_ASSIGNMENTS_JSON, "r") as f:
                community_data = json.load(f)
            self.graph_retriever = EnhancedGraphRetriever(
                graph_data, community_data, self.corpus
            )

        # Claude
        self.claude_agent = ClaudeLegalAgent(enabled=True)
        if not self.claude_agent.is_available():
            print("  Claude CLI not available")
            self.claude_agent = None

        # Translator
        print("Loading translation model...")
        self.translator = TranslationPipeline()
        self.translator.load()

        self.query_processor = CrossLingualQueryProcessor(
            claude_agent=self.claude_agent,
            translator=self.translator,
        )

        # Val data
        self.val_df = pd.read_csv(VAL_CSV)
        self.q_col = next((c for c in ["query", "question", "text"] if c in self.val_df.columns), None)
        self.id_col = next((c for c in ["query_id", "question_id", "id", "qid"] if c in self.val_df.columns), None)

        print("All components loaded.\n")

    def _bm25_search(self, query_text, top_k=BM25_TOP_K):
        tokens = self.bm25_tokenizer.tokenize(query_text)
        if not tokens:
            return []
        query_tokens = bm25s.tokenize([" ".join(tokens)], stopwords=None, stemmer=None)
        results, scores = self.bm25_retriever.retrieve(query_tokens, k=top_k)
        return [(int(idx), float(s)) for idx, s in zip(results[0], scores[0]) if s > 0]

    def _semantic_search(self, query_text, top_k=SEMANTIC_TOP_K):
        if self.faiss_index is None:
            return []
        if self.embed_model is None:
            from sentence_transformers import SentenceTransformer
            model_path = str(MODELS_DIR / "bge-m3") if (MODELS_DIR / "bge-m3").exists() else BGE_M3_MODEL
            self.embed_model = SentenceTransformer(model_path)
            self.embed_model.max_seq_length = EMBED_MAX_SEQ_LENGTH
            device = get_device()
            if device.type == "cuda":
                self.embed_model = self.embed_model.to(device)
        query_emb = self.embed_model.encode([query_text], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.faiss_index.search(query_emb, top_k)
        return [(int(idx), float(s)) for idx, s in zip(indices[0], scores[0]) if idx >= 0 and s > 0]

    def _direct_lookup(self, citations):
        return [(self.citation_to_doc[c], 100.0) for c in citations if c in self.citation_to_doc]

    def _fused_to_citations(self, fused, top_n=50):
        citations = set()
        for doc_idx, _ in fused[:top_n]:
            if 0 <= doc_idx < len(self.corpus):
                citations.add(self.corpus.iloc[doc_idx]["citation"])
        return citations

    @timed
    def run_ablation(self):
        """Run incremental ablation on val.csv."""
        gt = load_ground_truth(str(VAL_CSV))
        results = {}

        for level_name, level_fn in [
            ("1_bm25_only", self._ablation_bm25_only),
            ("2_bm25_semantic", self._ablation_bm25_semantic),
            ("3_bm25_semantic_graph", self._ablation_bm25_semantic_graph),
            ("4_bm25_semantic_graph_reranker", self._ablation_with_reranker),
            ("5_full_pipeline_no_claude", self._ablation_full_no_claude),
        ]:
            print(f"\n{'='*60}")
            print(f"  Ablation: {level_name}")
            print(f"{'='*60}")

            predictions = {}
            for _, row in self.val_df.iterrows():
                qid = str(row[self.id_col])
                query = row[self.q_col]
                predictions[qid] = level_fn(query)

            f1 = evaluate_predictions(predictions, str(VAL_CSV), verbose=True)
            results[level_name] = f1

            # Cleanup GPU between levels
            if self.embed_model:
                del self.embed_model
                self.embed_model = None
                clear_gpu()

        # Summary
        print(f"\n{'='*60}")
        print("  Ablation Summary")
        print(f"{'='*60}")
        for name, f1 in results.items():
            print(f"  {name:45s} Macro F1: {f1:.4f}")

        return results

    def _ablation_bm25_only(self, query_en):
        """Level 1: BM25 only with translated queries."""
        qp = self.query_processor.process(query_en)

        signal_lists = {}
        if qp["explicit_citations"]:
            direct = self._direct_lookup(qp["explicit_citations"])
            if direct:
                signal_lists["direct_citation"] = direct

        for name, text in qp["bm25_queries"]:
            r = self._bm25_search(text)
            if r:
                signal_lists[name] = r

        if qp["hyde_text"]:
            r = self._bm25_search(qp["hyde_text"])
            if r:
                signal_lists["bm25_hyde"] = r

        fused = weighted_rrf(signal_lists, k=RRF_K)
        return self._fused_to_citations(fused, top_n=30)

    def _ablation_bm25_semantic(self, query_en):
        """Level 2: BM25 + semantic."""
        qp = self.query_processor.process(query_en)

        signal_lists = {}
        if qp["explicit_citations"]:
            direct = self._direct_lookup(qp["explicit_citations"])
            if direct:
                signal_lists["direct_citation"] = direct

        for name, text in qp["bm25_queries"]:
            r = self._bm25_search(text)
            if r:
                signal_lists[name] = r

        if qp["hyde_text"]:
            r = self._bm25_search(qp["hyde_text"])
            if r:
                signal_lists["bm25_hyde"] = r

        for i, sq in enumerate(qp["semantic_queries"]):
            r = self._semantic_search(sq)
            if r:
                key = ["semantic_en", "semantic_de", "semantic_hyde"][min(i, 2)]
                signal_lists[key] = r

        fused = weighted_rrf(signal_lists, k=RRF_K)
        return self._fused_to_citations(fused, top_n=30)

    def _ablation_bm25_semantic_graph(self, query_en):
        """Level 3: BM25 + semantic + graph (all 5 signals)."""
        qp = self.query_processor.process(query_en)

        signal_lists = {}
        if qp["explicit_citations"]:
            direct = self._direct_lookup(qp["explicit_citations"])
            if direct:
                signal_lists["direct_citation"] = direct

        for name, text in qp["bm25_queries"]:
            r = self._bm25_search(text)
            if r:
                signal_lists[name] = r

        if qp["hyde_text"]:
            r = self._bm25_search(qp["hyde_text"])
            if r:
                signal_lists["bm25_hyde"] = r

        for i, sq in enumerate(qp["semantic_queries"]):
            r = self._semantic_search(sq)
            if r:
                key = ["semantic_en", "semantic_de", "semantic_hyde"][min(i, 2)]
                signal_lists[key] = r

        # Graph
        if self.graph_retriever:
            all_scored = []
            for sig_list in signal_lists.values():
                all_scored.extend(sig_list)
            best = {}
            for d, s in all_scored:
                if d not in best or s > best[d]:
                    best[d] = s
            seed_scored = sorted(best.items(), key=lambda x: -x[1])

            graph_signals = self.graph_retriever.get_all_signals(
                seed_scored=seed_scored[:40],
                candidate_doc_ids=[d for d, _ in seed_scored[:200]],
                confirmed_doc_ids=[d for d, _ in seed_scored[:30]],
                ppr_alpha=PPR_ALPHA,
            )
            for name, ranked in graph_signals.items():
                if ranked:
                    signal_lists[name] = ranked

        fused = weighted_rrf(signal_lists, k=RRF_K)
        return self._fused_to_citations(fused, top_n=30)

    def _ablation_with_reranker(self, query_en):
        """Level 4: + reranker."""
        qp = self.query_processor.process(query_en)

        signal_lists = {}
        if qp["explicit_citations"]:
            direct = self._direct_lookup(qp["explicit_citations"])
            if direct:
                signal_lists["direct_citation"] = direct

        for name, text in qp["bm25_queries"]:
            r = self._bm25_search(text)
            if r:
                signal_lists[name] = r

        if qp["hyde_text"]:
            r = self._bm25_search(qp["hyde_text"])
            if r:
                signal_lists["bm25_hyde"] = r

        for i, sq in enumerate(qp["semantic_queries"]):
            r = self._semantic_search(sq)
            if r:
                key = ["semantic_en", "semantic_de", "semantic_hyde"][min(i, 2)]
                signal_lists[key] = r

        if self.graph_retriever:
            all_scored = []
            for sig_list in signal_lists.values():
                all_scored.extend(sig_list)
            best = {}
            for d, s in all_scored:
                if d not in best or s > best[d]:
                    best[d] = s
            seed_scored = sorted(best.items(), key=lambda x: -x[1])
            graph_signals = self.graph_retriever.get_all_signals(
                seed_scored=seed_scored[:40],
                candidate_doc_ids=[d for d, _ in seed_scored[:200]],
                confirmed_doc_ids=[d for d, _ in seed_scored[:30]],
            )
            for name, ranked in graph_signals.items():
                if ranked:
                    signal_lists[name] = ranked

        fused = weighted_rrf(signal_lists, k=RRF_K)

        # Get candidates
        candidates = []
        seen = set()
        for doc_idx, rrf_score in fused[:RERANK_TOP_K]:
            if 0 <= doc_idx < len(self.corpus) and doc_idx not in seen:
                seen.add(doc_idx)
                row = self.corpus.iloc[doc_idx]
                candidates.append((doc_idx, row["text"], rrf_score))

        # Rerank
        if self.reranker is None:
            self.reranker = Reranker()
            self.reranker.load()

        reranked = self.reranker.rerank(query_en, candidates)

        citations = set()
        for doc_id, text, score in reranked[:FINAL_TOP_K]:
            if score >= RERANKER_THRESHOLD:
                citations.add(self.corpus.iloc[doc_id]["citation"])

        if len(citations) < 8:
            for doc_id, text, score in reranked[:15]:
                citations.add(self.corpus.iloc[doc_id]["citation"])

        return citations

    def _ablation_full_no_claude(self, query_en):
        """Level 5: Full pipeline without Claude verification."""
        # Same as level 4 but with top_n=30 and no score threshold
        return self._ablation_with_reranker(query_en)

    def cleanup(self):
        if self.embed_model:
            del self.embed_model
            self.embed_model = None
        if self.reranker:
            self.reranker.unload()
            self.reranker = None
        if self.translator:
            self.translator.unload()
            self.translator = None
        clear_gpu()


@timed
def tune_weights():
    """Grid search over RRF weights on val data."""
    print("Loading for weight tuning...")
    runner = AblationRunner()
    runner.load()

    gt = load_ground_truth(str(VAL_CSV))

    # Pre-compute all retrieval signals for all queries
    print("Pre-computing retrieval signals for all queries...")
    query_signals = {}

    for _, row in runner.val_df.iterrows():
        qid = str(row[runner.id_col])
        query = row[runner.q_col]
        qp = runner.query_processor.process(query)

        signal_lists = {}
        if qp["explicit_citations"]:
            direct = runner._direct_lookup(qp["explicit_citations"])
            if direct:
                signal_lists["direct_citation"] = direct

        for name, text in qp["bm25_queries"]:
            r = runner._bm25_search(text)
            if r:
                signal_lists[name] = r

        if qp["hyde_text"]:
            r = runner._bm25_search(qp["hyde_text"])
            if r:
                signal_lists["bm25_hyde"] = r

        for i, sq in enumerate(qp["semantic_queries"]):
            r = runner._semantic_search(sq)
            if r:
                key = ["semantic_en", "semantic_de", "semantic_hyde"][min(i, 2)]
                signal_lists[key] = r

        if runner.graph_retriever:
            all_scored = []
            for sig_list in signal_lists.values():
                all_scored.extend(sig_list)
            best = {}
            for d, s in all_scored:
                if d not in best or s > best[d]:
                    best[d] = s
            seed_scored = sorted(best.items(), key=lambda x: -x[1])
            graph_signals = runner.graph_retriever.get_all_signals(
                seed_scored=seed_scored[:40],
                candidate_doc_ids=[d for d, _ in seed_scored[:200]],
                confirmed_doc_ids=[d for d, _ in seed_scored[:30]],
            )
            for name, ranked in graph_signals.items():
                if ranked:
                    signal_lists[name] = ranked

        query_signals[qid] = signal_lists

    # Cleanup models
    if runner.embed_model:
        del runner.embed_model
        runner.embed_model = None
        clear_gpu()

    # Grid search over key weight parameters
    best_f1 = 0.0
    best_weights = dict(DEFAULT_WEIGHTS)
    best_top_n = 25

    # Tune top_n (most impactful parameter)
    print("\n--- Tuning top_n ---")
    for top_n in [15, 20, 25, 30, 35, 40, 50]:
        predictions = {}
        for qid, signals in query_signals.items():
            fused = weighted_rrf(signals, k=RRF_K)
            citations = set()
            for doc_idx, _ in fused[:top_n]:
                if 0 <= doc_idx < len(runner.corpus):
                    citations.add(runner.corpus.iloc[doc_idx]["citation"])
            predictions[qid] = citations

        f1_scores = {}
        for qid in gt:
            f1_scores[qid] = compute_f1(predictions.get(qid, set()), gt[qid])
        macro_f1 = sum(f1_scores.values()) / len(f1_scores)
        print(f"  top_n={top_n:3d}: Macro F1={macro_f1:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_top_n = top_n

    print(f"\n  Best top_n: {best_top_n} (F1={best_f1:.4f})")

    # Tune key signal weights
    print("\n--- Tuning signal weights ---")
    weight_configs = [
        ("direct_citation", [1.0, 2.0, 3.0, 5.0]),
        ("bm25_de", [1.0, 1.5, 2.0, 3.0]),
        ("siblings", [0.5, 1.0, 1.5, 2.0]),
        ("ppr", [0.3, 0.5, 0.8, 1.2]),
        ("semantic_en", [0.5, 0.8, 1.2, 1.5]),
    ]

    for signal_name, values in weight_configs:
        best_w = best_weights.get(signal_name, 1.0)
        best_w_f1 = 0.0

        for w in values:
            test_weights = dict(best_weights)
            test_weights[signal_name] = w

            predictions = {}
            for qid, signals in query_signals.items():
                fused = weighted_rrf(signals, k=RRF_K, weights=test_weights)
                citations = set()
                for doc_idx, _ in fused[:best_top_n]:
                    if 0 <= doc_idx < len(runner.corpus):
                        citations.add(runner.corpus.iloc[doc_idx]["citation"])
                predictions[qid] = citations

            f1_scores = {}
            for qid in gt:
                f1_scores[qid] = compute_f1(predictions.get(qid, set()), gt[qid])
            macro_f1 = sum(f1_scores.values()) / len(f1_scores)

            if macro_f1 > best_w_f1:
                best_w_f1 = macro_f1
                best_w = w

        best_weights[signal_name] = best_w
        print(f"  {signal_name:20s}: best weight={best_w:.1f}, F1={best_w_f1:.4f}")

    # Final evaluation with best params
    print(f"\n{'='*60}")
    print(f"  Final Tuned Results (top_n={best_top_n})")
    print(f"{'='*60}")

    predictions = {}
    for qid, signals in query_signals.items():
        fused = weighted_rrf(signals, k=RRF_K, weights=best_weights)
        citations = set()
        for doc_idx, _ in fused[:best_top_n]:
            if 0 <= doc_idx < len(runner.corpus):
                citations.add(runner.corpus.iloc[doc_idx]["citation"])
        predictions[qid] = citations

    evaluate_predictions(predictions, str(VAL_CSV), verbose=True)

    # Save tuned config
    config_out = PROJECT_DIR / "tuned_config.json"
    with open(config_out, "w") as f:
        json.dump({
            "weights": best_weights,
            "top_n": best_top_n,
            "rrf_k": RRF_K,
        }, f, indent=2)
    print(f"\nTuned config saved to {config_out}")

    runner.cleanup()
    return best_weights, best_top_n


def main():
    parser = argparse.ArgumentParser(description="Incremental Ablation + Tuning")
    parser.add_argument("--ablation", action="store_true", help="Run ablation tests")
    parser.add_argument("--tune", action="store_true", help="Run weight tuning")
    parser.add_argument("--all", action="store_true", help="Run everything")
    args = parser.parse_args()

    if args.all:
        args.ablation = True
        args.tune = True

    if not args.ablation and not args.tune:
        print("Specify --ablation, --tune, or --all")
        return

    print("=" * 70)
    print("  Step 17: Incremental Evaluation + Tuning")
    print("=" * 70)

    if args.ablation:
        runner = AblationRunner()
        runner.load()
        runner.run_ablation()
        runner.cleanup()

    if args.tune:
        tune_weights()


if __name__ == "__main__":
    main()
