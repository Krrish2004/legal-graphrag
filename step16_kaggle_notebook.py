"""Step 16: Self-contained Kaggle submission notebook.

This file generates a standalone Python script that can be pasted into
a Kaggle notebook. All code is inlined — no external imports from this project.

Can also be run locally for testing.

Run locally:  python step16_kaggle_notebook.py --local
Generate:     python step16_kaggle_notebook.py --generate > kaggle_submission.py
"""

KAGGLE_NOTEBOOK_CODE = r'''
#!/usr/bin/env python3
"""Hybrid GraphRAG for Swiss Legal Citation Retrieval — Kaggle Submission.

Self-contained notebook. All indices and models loaded from Kaggle datasets.
"""

import gc
import json
import os
import pickle
import re
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch

# ── Environment ────────────────────────────────────────────────────────────
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── Paths (Update these to match your Kaggle dataset names) ───────────────
IS_KAGGLE = Path("/kaggle").exists()

if IS_KAGGLE:
    INDICES_DIR = Path("/kaggle/input/legal-graphrag-indices")
    MODELS_DIR = Path("/kaggle/input/legal-graphrag-models")
    DATA_DIR = Path("/kaggle/input/legal-graphrag-data")
    # Competition data may also be at:
    COMP_DIR = Path("/kaggle/input/llm-agentic-legal-information-retrieval")
    OUTPUT_DIR = Path("/kaggle/working")
else:
    # Local testing
    PROJECT_DIR = Path("/home/krrish/Desktop/Project/legal")
    INDICES_DIR = PROJECT_DIR / "artifacts"
    MODELS_DIR = INDICES_DIR / "models"
    DATA_DIR = PROJECT_DIR
    COMP_DIR = PROJECT_DIR
    OUTPUT_DIR = PROJECT_DIR

CORPUS_PATH = INDICES_DIR / "corpus.parquet"
BM25_INDEX_DIR = INDICES_DIR / "bm25_index"
FAISS_INDEX_PATH = INDICES_DIR / "faiss_index" / "index.faiss"
GRAPH_PATH = INDICES_DIR / "citation_graph.pickle"
COMMUNITY_PATH = INDICES_DIR / "community_assignments.json"

PER_QUERY_TIMEOUT = 900  # 15 minutes

# ── German Stopwords ──────────────────────────────────────────────────────
GERMAN_STOPWORDS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen",
    "einem", "einer", "eines", "und", "oder", "aber", "als", "auch",
    "auf", "aus", "bei", "bin", "bis", "da", "dass", "denn", "doch",
    "du", "durch", "er", "es", "für", "hat", "hier", "ich", "ihm",
    "ihn", "ihr", "im", "in", "ist", "ja", "kann", "man", "mit",
    "nach", "nicht", "noch", "nun", "nur", "ob", "ohne", "sehr",
    "sein", "sich", "sie", "sind", "so", "schon", "um", "und",
    "uns", "von", "vor", "was", "wenn", "wer", "wie", "will",
    "wird", "zu", "zum", "zur", "über", "wir", "haben", "hatte",
    "waren", "worden", "wurde", "würde", "können", "müssen",
    "sollen", "dürfen", "dieser", "diese", "dieses", "diesen",
    "diesem", "alle", "allem", "allen", "aller", "alles",
    "andere", "anderem", "anderen", "anderer", "anderes",
    "keine", "keinem", "keinen", "keiner", "keines", "kein",
    "mehr", "zwischen", "unter", "gegen", "vom", "beim",
    "also", "bereits", "dabei", "dann", "dort", "etwa",
    "gar", "ganz", "hin", "immer", "jetzt", "jedoch",
    "muss", "nichts", "nämlich", "seit", "solche", "sowie",
    "weil", "wurden", "bereits", "deren", "dessen", "dazu",
    "daher", "somit", "insbesondere", "gemäss", "gemäß",
    "bzw", "vgl", "abs", "art", "nr", "lit", "ziff",
}


# ── Utilities ─────────────────────────────────────────────────────────────

def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_citation_to_parent(citation):
    m = re.search(r'BGE\s+(\d+)\s+([IVX]+)\s+(\d+)', citation)
    if m:
        return f"BGE {m.group(1)} {m.group(2)} {m.group(3)}"
    m = re.search(r'(\d[A-Z])[_.](\d+)/(\d{4})', citation)
    if m:
        return f"{m.group(1)}_{m.group(2)}/{m.group(3)}"
    m = re.search(r'Art\.\s*(\d+\w*)\s+([A-Z][A-Za-z]{1,})', citation)
    if m:
        return f"Art. {m.group(1)} {m.group(2)}"
    return re.sub(r'\s+[ES]\.\s*[\d.]+.*$', '', citation).strip() or citation


def reciprocal_rank_fusion(result_lists, k=60):
    scores = defaultdict(float)
    for result_list in result_lists:
        for rank, (doc_id, _score) in enumerate(result_list):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


# ── German Tokenizer ─────────────────────────────────────────────────────

class GermanTokenizer:
    def __init__(self):
        import Stemmer as PyStemmer
        self.stemmer = PyStemmer.Stemmer("german")
        self.split_pattern = re.compile(r'[^a-zäöüß0-9]+')

    def tokenize(self, text):
        if not isinstance(text, str):
            return []
        tokens = self.split_pattern.split(text.lower())
        tokens = [t for t in tokens if t and t not in GERMAN_STOPWORDS and len(t) > 1]
        if tokens:
            tokens = self.stemmer.stemWords(tokens)
        return tokens


# ── Graph Retriever ──────────────────────────────────────────────────────

class GraphRetriever:
    def __init__(self, graph_data, community_data, corpus):
        self.graph = graph_data["graph"]
        self.parent_to_idx = graph_data["parent_to_idx"]
        self.parent_to_docs = graph_data["parent_to_docs"]
        self.community_data = community_data
        self.doc_to_parent = {}
        for _, row in corpus.iterrows():
            self.doc_to_parent[int(row["doc_id"])] = row["parent_case"]

    def personalized_pagerank(self, seed_doc_ids, top_k=50, alpha=0.85):
        seed_parents = set()
        for did in seed_doc_ids:
            p = self.doc_to_parent.get(did)
            if p and p in self.parent_to_idx:
                seed_parents.add(p)
        if not seed_parents:
            return []
        reset = [0.0] * self.graph.vcount()
        w = 1.0 / len(seed_parents)
        for p in seed_parents:
            reset[self.parent_to_idx[p]] = w
        ppr = self.graph.personalized_pagerank(
            reset=reset, damping=alpha, directed=True,
            weights="weight" if "weight" in self.graph.es.attributes() else None,
        )
        scored = sorted(enumerate(ppr), key=lambda x: -x[1])
        result = []
        for ni, sc in scored[:top_k * 2]:
            if sc <= 0:
                break
            parent = self.graph.vs[ni]["name"]
            for did in self.parent_to_docs.get(parent, []):
                result.append((did, sc))
            if len(result) >= top_k:
                break
        return result[:top_k]

    def community_expansion(self, seed_doc_ids, max_per=20, level="level_0"):
        if level not in self.community_data:
            return []
        assignments = self.community_data[level]["assignments"]
        comms = set()
        for did in seed_doc_ids:
            p = self.doc_to_parent.get(did)
            if p and p in assignments:
                comms.add(assignments[p])
        if not comms:
            return []
        members = defaultdict(list)
        for p, c in assignments.items():
            if c in comms:
                members[c].append(p)
        result = []
        for c in comms:
            for p in members[c][:max_per]:
                for did in self.parent_to_docs.get(p, []):
                    result.append((did, 1.0 / (1 + len(members[c]))))
        return result

    def co_citation_boost(self, seed_doc_ids, top_k=30):
        seed_parents = set()
        for did in seed_doc_ids:
            p = self.doc_to_parent.get(did)
            if p and p in self.parent_to_idx:
                seed_parents.add(p)
        if not seed_parents:
            return []
        scores = defaultdict(float)
        for p in seed_parents:
            idx = self.parent_to_idx[p]
            for ni in self.graph.neighbors(idx, mode="all"):
                np_ = self.graph.vs[ni]["name"]
                if np_ not in seed_parents:
                    scores[np_] += 1.0
        if not scores:
            return []
        mx = max(scores.values())
        result = []
        for p, sc in sorted(scores.items(), key=lambda x: -x[1])[:top_k]:
            for did in self.parent_to_docs.get(p, []):
                result.append((did, sc / mx))
        return result


# ── Main Pipeline ────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("=" * 60)
    print("  Hybrid GraphRAG — Swiss Legal Citation Retrieval")
    print("=" * 60)

    # Load corpus
    print("\nLoading corpus...")
    corpus = pd.read_parquet(CORPUS_PATH)
    print(f"  {len(corpus):,} documents")

    # Load BM25
    print("Loading BM25 index...")
    import bm25s
    bm25_retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)
    tokenizer = GermanTokenizer()

    # Load FAISS
    print("Loading FAISS index...")
    faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
    print(f"  {faiss_index.ntotal:,} vectors")

    # Load graph (optional)
    graph_retriever = None
    if GRAPH_PATH.exists() and COMMUNITY_PATH.exists():
        print("Loading citation graph...")
        with open(GRAPH_PATH, "rb") as f:
            graph_data = pickle.load(f)
        with open(COMMUNITY_PATH, "r") as f:
            community_data = json.load(f)
        graph_retriever = GraphRetriever(graph_data, community_data, corpus)
        print(f"  {graph_data['graph'].vcount():,} nodes")

    # Load test data
    print("Loading test data...")
    test_path = None
    for candidate in [
        COMP_DIR / "test.csv",
        DATA_DIR / "test.csv",
    ]:
        if candidate.exists():
            test_path = candidate
            break
    if test_path is None:
        print("  ERROR: test.csv not found!")
        sys.exit(1)

    test_df = pd.read_csv(test_path)
    q_col = next((c for c in ["query", "question", "text"] if c in test_df.columns), None)
    id_col = next((c for c in ["query_id", "question_id", "id", "qid"] if c in test_df.columns), None)
    if id_col is None:
        test_df["query_id"] = test_df.index.astype(str)
        id_col = "query_id"
    print(f"  {len(test_df)} queries")

    # Load embedding model
    print("Loading BGE-M3...")
    from sentence_transformers import SentenceTransformer
    bge_path = MODELS_DIR / "bge-m3"
    embed_model = SentenceTransformer(str(bge_path))
    embed_model.max_seq_length = 512
    device = get_device()
    if device.type == "cuda":
        embed_model = embed_model.to(device)

    # Load translation model
    translator = None
    trans_path = MODELS_DIR / "opus-mt-en-de"
    if trans_path.exists():
        print("Loading translation model...")
        from transformers import MarianMTModel, MarianTokenizer
        trans_tokenizer = MarianTokenizer.from_pretrained(str(trans_path))
        trans_model = MarianMTModel.from_pretrained(str(trans_path)).to(device)
        translator = (trans_model, trans_tokenizer)

    # Load reranker
    reranker = None
    reranker_path = MODELS_DIR / "bge-reranker-v2-m3"
    if reranker_path.exists():
        print("Loading reranker...")
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(str(reranker_path), device=str(device))

    # Load LLM (if enough VRAM)
    llm = None
    llm_tokenizer_obj = None
    llm_path = MODELS_DIR / "qwen2.5-7b-instruct-gptq-int4"
    if llm_path.exists() and IS_KAGGLE:
        print("Loading LLM...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        llm_tokenizer_obj = AutoTokenizer.from_pretrained(str(llm_path))
        # On Kaggle T4x2, put on second GPU
        device_map = "auto"
        if torch.cuda.device_count() > 1:
            device_map = {"": 1}
        llm = AutoModelForCausalLM.from_pretrained(
            str(llm_path), device_map=device_map, torch_dtype="auto",
        )

    print(f"\nSetup complete in {time.time()-t_start:.0f}s")

    # ── Process Queries ──────────────────────────────────────────────────
    print("\nProcessing queries...")
    submissions = []

    for qi, (_, row) in enumerate(test_df.iterrows()):
        qid = str(row[id_col])
        query = row[q_col]
        q_start = time.time()
        print(f"\n  Q{qid} ({qi+1}/{len(test_df)}): {query[:60]}...")

        try:
            # Translate
            query_de = query
            if translator is not None:
                inp = translator[1](query, return_tensors="pt", truncation=True, max_length=512)
                inp = {k: v.to(device) for k, v in inp.items()}
                with torch.no_grad():
                    out = translator[0].generate(**inp, max_new_tokens=512, num_beams=4)
                query_de = translator[1].decode(out[0], skip_special_tokens=True)

            # BM25 (EN + DE)
            def bm25_search(text, top_k=100):
                toks = tokenizer.tokenize(text)
                if not toks:
                    return []
                qt = bm25s.tokenize([" ".join(toks)], stopwords=None, stemmer=None)
                r, s = bm25_retriever.retrieve(qt, k=top_k)
                return [(int(i), float(sc)) for i, sc in zip(r[0], s[0]) if sc > 0]

            bm25_en = bm25_search(query)
            bm25_de = bm25_search(query_de) if query_de != query else []

            # Semantic (EN + DE)
            def sem_search(text, top_k=100):
                qe = embed_model.encode([text], normalize_embeddings=True).astype(np.float32)
                sc, idx = faiss_index.search(qe, top_k)
                return [(int(i), float(s)) for i, s in zip(idx[0], sc[0]) if s > 0]

            sem_en = sem_search(query)
            sem_de = sem_search(query_de) if query_de != query else []

            # Graph
            ppr_r, comm_r, co_r = [], [], []
            if graph_retriever:
                seeds = list(dict.fromkeys(
                    [d for d, _ in (bm25_en + sem_en + bm25_de + sem_de)[:40]]
                ))[:20]
                ppr_r = graph_retriever.personalized_pagerank(seeds)
                comm_r = graph_retriever.community_expansion(seeds)
                co_r = graph_retriever.co_citation_boost(seeds)

            # RRF fusion
            all_lists = [l for l in [bm25_en, bm25_de, sem_en, sem_de, ppr_r, comm_r, co_r] if l]
            fused = reciprocal_rank_fusion(all_lists, k=60)

            # Get candidates with text
            candidates = []
            seen = set()
            for doc_idx, rrf_score in fused[:200]:
                if 0 <= doc_idx < len(corpus) and doc_idx not in seen:
                    seen.add(doc_idx)
                    candidates.append((doc_idx, corpus.iloc[doc_idx]["text"], rrf_score))

            # Rerank
            if reranker and candidates:
                pairs = [(query, t) for _, t, _ in candidates]
                scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                reranked = sorted(
                    zip(candidates, scores), key=lambda x: -x[1]
                )
                candidates = [(c[0], c[1], float(s)) for c, s in reranked[:50]]

            # LLM verification (if available)
            if llm is not None and llm_tokenizer_obj is not None and len(candidates) > 0:
                verified = []
                for doc_idx, text, score in candidates[:30]:
                    citation = corpus.iloc[doc_idx]["citation"]
                    prompt = (
                        f"Rate relevance 0-10 of this Swiss legal source to the question.\n"
                        f"Question: {query}\nCitation: {citation}\n"
                        f"Text: {text[:400]}\nScore (just number):"
                    )
                    messages = [{"role": "user", "content": prompt}]
                    inp_text = llm_tokenizer_obj.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inp = llm_tokenizer_obj(inp_text, return_tensors="pt").to(llm.device)
                    with torch.no_grad():
                        out = llm.generate(**inp, max_new_tokens=10, temperature=0.1, do_sample=True, top_p=0.9)
                    resp = llm_tokenizer_obj.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                    nums = re.findall(r'\d+', resp)
                    llm_score = int(nums[0]) if nums else 0
                    if llm_score >= 5:
                        verified.append((doc_idx, text, llm_score / 10.0))
                if verified:
                    candidates = verified

            # Extract final citations
            final_citations = set()
            for doc_idx, text, score in candidates:
                if 0 <= doc_idx < len(corpus):
                    final_citations.add(corpus.iloc[doc_idx]["citation"])

            # Fallback: ensure at least some citations
            if len(final_citations) < 5:
                for doc_idx, rrf_score in fused[:20]:
                    if 0 <= doc_idx < len(corpus):
                        final_citations.add(corpus.iloc[doc_idx]["citation"])

        except Exception as e:
            print(f"    ERROR: {e}")
            # Fallback: BM25-only top 20
            final_citations = set()
            bm25_fallback = bm25_search(query, top_k=20)
            for doc_idx, _ in bm25_fallback:
                if 0 <= doc_idx < len(corpus):
                    final_citations.add(corpus.iloc[doc_idx]["citation"])

        elapsed = time.time() - q_start
        print(f"    → {len(final_citations)} citations in {elapsed:.0f}s")

        submissions.append({
            "query_id": qid,
            "predicted_citations": ";".join(sorted(final_citations)),
        })

    # ── Save Submission ──────────────────────────────────────────────────
    sub_df = pd.DataFrame(submissions)
    sub_path = OUTPUT_DIR / "submission.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"\n{'='*60}")
    print(f"  Submission saved: {sub_path}")
    print(f"  Total time: {(time.time()-t_start)/60:.1f} min")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
'''


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="Print notebook code to stdout")
    parser.add_argument("--local", action="store_true", help="Run locally for testing")
    parser.add_argument("--save", type=str, default=None, help="Save to file")
    args = parser.parse_args()

    if args.generate:
        print(KAGGLE_NOTEBOOK_CODE)
    elif args.save:
        with open(args.save, "w") as f:
            f.write(KAGGLE_NOTEBOOK_CODE)
        print(f"Saved to {args.save}")
    elif args.local:
        # Execute locally
        exec(KAGGLE_NOTEBOOK_CODE, {"__name__": "__main__"})
    else:
        # Default: save to kaggle_submission.py
        from config import PROJECT_DIR
        out_path = PROJECT_DIR / "kaggle_submission.py"
        with open(out_path, "w") as f:
            f.write(KAGGLE_NOTEBOOK_CODE)
        print(f"Kaggle submission script saved to {out_path}")
        print(f"  Run locally: python {out_path}")
        print(f"  Or paste contents into a Kaggle notebook")


if __name__ == "__main__":
    main()
