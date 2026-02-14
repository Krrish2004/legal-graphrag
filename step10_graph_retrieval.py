"""Step 10: Graph-based retrieval: PPR + community expansion + co-citation.

Uses citation graph and community structure to expand retrieval results.
Evaluates combined BM25 + semantic + graph retrieval on val.csv.

Run: python step10_graph_retrieval.py
"""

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
    SEMANTIC_TOP_K, BM25_TOP_K, GRAPH_PPR_TOP_K,
    COMMUNITY_EXPAND_MAX, PPR_ALPHA, RRF_K, BGE_M3_MODEL,
)
from evaluation import evaluate_predictions
from step07_semantic_retrieval import reciprocal_rank_fusion
from step03_bm25_index import GermanTokenizer
from utils import timed, clear_gpu, get_device, parse_citation_to_parent

try:
    import bm25s
    import igraph as ig
except ImportError:
    print("Missing packages. Install: pip install bm25s igraph")
    sys.exit(1)


class GraphRetriever:
    """Graph-based retrieval using PPR, community expansion, and co-citation."""

    def __init__(self, graph_data: dict, community_data: dict, corpus: pd.DataFrame):
        self.graph = graph_data["graph"]
        self.parent_to_idx = graph_data["parent_to_idx"]
        self.parent_to_docs = graph_data["parent_to_docs"]
        self.community_data = community_data
        self.corpus = corpus

        # Build doc_id → parent mapping
        self.doc_to_parent = {}
        for _, row in corpus.iterrows():
            self.doc_to_parent[int(row["doc_id"])] = row["parent_case"]

    def personalized_pagerank(
        self, seed_doc_ids: list[int], top_k: int = 50, alpha: float = 0.85
    ) -> list[tuple[int, float]]:
        """Run PPR from seed documents, return ranked doc_ids."""
        # Convert doc_ids to graph node indices
        seed_parents = set()
        for doc_id in seed_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if parent and parent in self.parent_to_idx:
                seed_parents.add(parent)

        if not seed_parents:
            return []

        # Build reset vector
        reset_vector = [0.0] * self.graph.vcount()
        weight = 1.0 / len(seed_parents)
        for parent in seed_parents:
            idx = self.parent_to_idx[parent]
            reset_vector[idx] = weight

        # Run PPR
        ppr_scores = self.graph.personalized_pagerank(
            reset=reset_vector,
            damping=alpha,
            directed=True,
            weights="weight" if "weight" in self.graph.es.attributes() else None,
        )

        # Rank nodes by PPR score
        scored = [(i, score) for i, score in enumerate(ppr_scores) if score > 0]
        scored.sort(key=lambda x: -x[1])

        # Convert back to doc_ids (expand parent → all its doc_ids)
        result = []
        for node_idx, score in scored[:top_k * 2]:
            parent = self.graph.vs[node_idx]["name"]
            doc_ids = self.parent_to_docs.get(parent, [])
            for did in doc_ids:
                result.append((did, score))
            if len(result) >= top_k:
                break

        return result[:top_k]

    def community_expansion(
        self, seed_doc_ids: list[int], max_per_community: int = 20, level: str = "level_0"
    ) -> list[tuple[int, float]]:
        """Retrieve community members of seed documents."""
        if level not in self.community_data:
            return []

        assignments = self.community_data[level]["assignments"]

        # Find communities of seed docs
        seed_communities = set()
        for doc_id in seed_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if parent and parent in assignments:
                seed_communities.add(assignments[parent])

        if not seed_communities:
            return []

        # Collect all docs in those communities
        result = []
        community_members = defaultdict(list)
        for parent, comm_id in assignments.items():
            if comm_id in seed_communities:
                community_members[comm_id].append(parent)

        for comm_id in seed_communities:
            members = community_members[comm_id][:max_per_community]
            for parent in members:
                doc_ids = self.parent_to_docs.get(parent, [])
                for did in doc_ids:
                    result.append((did, 1.0 / (1 + len(members))))

        return result

    def co_citation_boost(
        self, seed_doc_ids: list[int], top_k: int = 30
    ) -> list[tuple[int, float]]:
        """Boost documents that share citations with seed documents."""
        seed_parents = set()
        for doc_id in seed_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if parent and parent in self.parent_to_idx:
                seed_parents.add(parent)

        if not seed_parents:
            return []

        # Find neighbors of seed nodes
        co_citation_scores = defaultdict(float)
        for parent in seed_parents:
            idx = self.parent_to_idx[parent]
            neighbors = self.graph.neighbors(idx, mode="all")
            for neighbor_idx in neighbors:
                neighbor_parent = self.graph.vs[neighbor_idx]["name"]
                if neighbor_parent not in seed_parents:
                    co_citation_scores[neighbor_parent] += 1.0

        # Normalize and convert to doc_ids
        if not co_citation_scores:
            return []

        max_score = max(co_citation_scores.values())
        result = []
        for parent, score in sorted(co_citation_scores.items(), key=lambda x: -x[1])[:top_k]:
            norm_score = score / max_score
            doc_ids = self.parent_to_docs.get(parent, [])
            for did in doc_ids:
                result.append((did, norm_score))

        return result


@timed
def run_graph_retrieval():
    """Run full BM25 + semantic + graph retrieval and evaluate."""
    # Load corpus
    print("Loading corpus...")
    corpus = pd.read_parquet(CORPUS_PARQUET)

    # Load graph
    print("Loading citation graph...")
    with open(CITATION_GRAPH_PICKLE, "rb") as f:
        graph_data = pickle.load(f)
    print(f"  {graph_data['graph'].vcount():,} nodes, {graph_data['graph'].ecount():,} edges")

    # Load communities
    print("Loading community assignments...")
    with open(COMMUNITY_ASSIGNMENTS_JSON, "r") as f:
        community_data = json.load(f)

    graph_retriever = GraphRetriever(graph_data, community_data, corpus)

    # Load FAISS
    print("Loading FAISS index...")
    index = faiss.read_index(str(FAISS_INDEX_DIR / "index.faiss"))

    # Load BM25
    print("Loading BM25 index...")
    bm25_retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)
    tokenizer = GermanTokenizer()

    # Load embedding model
    print("Loading BGE-M3...")
    from sentence_transformers import SentenceTransformer
    model_path = str(MODELS_DIR / "bge-m3") if (MODELS_DIR / "bge-m3").exists() else BGE_M3_MODEL
    embed_model = SentenceTransformer(model_path)
    embed_model.max_seq_length = 512
    device = get_device()
    if device.type == "cuda":
        embed_model = embed_model.to(device)

    # Load eval data
    eval_path = VAL_CSV if VAL_CSV.exists() else TRAIN_CSV
    if not eval_path.exists():
        print("  *** No evaluation data found ***")
        return
    eval_df = pd.read_csv(eval_path)

    q_col = next((c for c in ["query", "question", "text"] if c in eval_df.columns), None)
    id_col = next((c for c in ["query_id", "question_id", "id", "qid"] if c in eval_df.columns), None)
    if q_col is None:
        print(f"  Cannot find question column: {eval_df.columns.tolist()}")
        return
    if id_col is None:
        eval_df["query_id"] = eval_df.index.astype(str)
        id_col = "query_id"

    # Run retrieval
    print("\nRunning multi-signal retrieval...")
    predictions = {}

    for _, row in eval_df.iterrows():
        qid = str(row[id_col])
        query = row[q_col]

        # 1. BM25 retrieval
        query_tokens = bm25s.tokenize(
            [" ".join(tokenizer.tokenize(query))],
            stopwords=None, stemmer=None,
        )
        bm25_results, bm25_scores = bm25_retriever.retrieve(query_tokens, k=BM25_TOP_K)
        bm25_ranked = [
            (int(idx), float(s))
            for idx, s in zip(bm25_results[0], bm25_scores[0]) if s > 0
        ]

        # 2. Semantic retrieval
        query_emb = embed_model.encode([query], normalize_embeddings=True).astype(np.float32)
        sem_scores, sem_indices = index.search(query_emb, SEMANTIC_TOP_K)
        semantic_ranked = [
            (int(idx), float(s))
            for idx, s in zip(sem_indices[0], sem_scores[0]) if s > 0
        ]

        # 3. Get seed doc_ids from BM25 + semantic top-20
        seed_ids = []
        for doc_id, _ in (bm25_ranked + semantic_ranked)[:40]:
            if doc_id not in seed_ids:
                seed_ids.append(doc_id)

        # 4. PPR from seeds
        ppr_ranked = graph_retriever.personalized_pagerank(
            seed_ids[:20], top_k=GRAPH_PPR_TOP_K, alpha=PPR_ALPHA
        )

        # 5. Community expansion
        community_ranked = graph_retriever.community_expansion(
            seed_ids[:20], max_per_community=COMMUNITY_EXPAND_MAX
        )

        # 6. Co-citation boost
        co_citation_ranked = graph_retriever.co_citation_boost(seed_ids[:20])

        # 7. RRF fusion of all signals
        all_lists = [
            bm25_ranked,
            semantic_ranked,
            ppr_ranked,
            community_ranked,
            co_citation_ranked,
        ]
        fused = reciprocal_rank_fusion(all_lists, k=RRF_K)

        # Top citations
        retrieved_citations = set()
        for doc_idx, rrf_score in fused[:50]:
            if 0 <= doc_idx < len(corpus):
                retrieved_citations.add(corpus.iloc[doc_idx]["citation"])
        predictions[qid] = retrieved_citations

    # Cleanup
    del embed_model
    clear_gpu()

    # Evaluate
    print(f"\n{'='*50}")
    print("  BM25 + Semantic + Graph Retrieval Results")
    print(f"{'='*50}")
    f1 = evaluate_predictions(predictions, str(eval_path), verbose=True)


def main():
    print("=" * 70)
    print("  Step 10: Graph-Enhanced Retrieval")
    print("=" * 70)
    run_graph_retrieval()


if __name__ == "__main__":
    main()
