"""Step 13: Full end-to-end Competition Pipeline.

Orchestrates the complete retrieval pipeline per query:
B1. Claude: Query Analysis + Translation
B2. Parallel Retrieval (BM25 x N variants + Semantic x M + direct citation lookup)
B3. Graph Expansion (PPR + HITS + community + bibliographic coupling + sibling)
B4. Weighted RRF fusion → top 300
B5. Cross-encoder reranking → scored candidates
B6. Claude: Batch verification of top 80
B7. Claude: Expansion decision → optional round 2
B8. Adaptive threshold → final citation set

Run: python step13_full_pipeline.py [--mode val|test|both] [--no-claude] [--no-graph] [--no-reranker]
"""

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict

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
from evaluation import evaluate_predictions
from step03_bm25_index import GermanTokenizer
from step11_reranker import Reranker
from step12_llm_pipeline import TranslationPipeline
from claude_client import ClaudeLegalAgent
from query_processor import CrossLingualQueryProcessor
from graph_retrieval_v2 import EnhancedGraphRetriever
from fusion import weighted_rrf, find_score_elbow, adaptive_citation_count, cross_signal_boost
from utils import timed, clear_gpu, get_device, load_json

try:
    import bm25s
except ImportError:
    print("Missing bm25s. Install: pip install bm25s")
    sys.exit(1)


class CompetitionPipeline:
    """Full competition pipeline with Claude agentic reasoning + GraphRAG."""

    def __init__(
        self,
        use_claude: bool = True,
        use_graph: bool = True,
        use_semantic: bool = True,
        use_reranker: bool = True,
        single_gpu_sequential: bool = True,
    ):
        self.use_claude = use_claude
        self.use_graph = use_graph
        self.use_semantic = use_semantic
        self.use_reranker = use_reranker
        self.single_gpu_sequential = single_gpu_sequential

        # Components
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

    @timed
    def load_all(self):
        """Load all indices and models."""
        # Corpus
        print("Loading corpus...")
        self.corpus = pd.read_parquet(CORPUS_PARQUET)
        print(f"  {len(self.corpus):,} documents")

        # Citation lookup
        self.citation_to_doc = {}
        for _, row in self.corpus.iterrows():
            self.citation_to_doc[row["citation"]] = int(row["doc_id"])

        # BM25
        print("Loading BM25 index...")
        self.bm25_retriever = bm25s.BM25.load(str(BM25_INDEX_DIR), load_corpus=False)
        self.bm25_tokenizer = GermanTokenizer()

        # FAISS (if available)
        if self.use_semantic and (FAISS_INDEX_DIR / "index.faiss").exists():
            print("Loading FAISS index...")
            import faiss
            self.faiss_index = faiss.read_index(str(FAISS_INDEX_DIR / "index.faiss"))
            print(f"  {self.faiss_index.ntotal:,} vectors")
        else:
            print("  FAISS index not available — semantic search disabled")
            self.use_semantic = False

        # Graph
        if self.use_graph and CITATION_GRAPH_PICKLE.exists():
            print("Loading citation graph...")
            with open(CITATION_GRAPH_PICKLE, "rb") as f:
                graph_data = pickle.load(f)
            print("Loading community assignments...")
            with open(COMMUNITY_ASSIGNMENTS_JSON, "r") as f:
                community_data = json.load(f)
            self.graph_retriever = EnhancedGraphRetriever(
                graph_data, community_data, self.corpus
            )
        else:
            print("  Citation graph not available — graph retrieval disabled")
            self.use_graph = False

        # Claude
        if self.use_claude:
            self.claude_agent = ClaudeLegalAgent(enabled=True)
            if not self.claude_agent.is_available():
                print("  Claude CLI not available — falling back to local models")
                self.use_claude = False
                self.claude_agent = None
            else:
                print("  Claude Sonnet available via CLI")

        # Translation pipeline (as Claude fallback or primary if no Claude)
        print("Loading translation model...")
        self.translator = TranslationPipeline()
        self.translator.load()

        # Query processor
        self.query_processor = CrossLingualQueryProcessor(
            claude_agent=self.claude_agent,
            translator=self.translator,
        )

        print("Pipeline loaded.")

    def _load_embed_model(self):
        """Lazily load embedding model."""
        if self.embed_model is not None:
            return
        from sentence_transformers import SentenceTransformer
        model_path = str(MODELS_DIR / "bge-m3") if (MODELS_DIR / "bge-m3").exists() else BGE_M3_MODEL
        device = get_device()  # raises if no CUDA
        self.embed_model = SentenceTransformer(model_path, device=str(device))
        self.embed_model.max_seq_length = EMBED_MAX_SEQ_LENGTH

    def _unload_embed_model(self):
        if self.embed_model is not None:
            del self.embed_model
            self.embed_model = None
            clear_gpu()

    def _bm25_search(self, query_text: str, top_k: int = BM25_TOP_K) -> list[tuple[int, float]]:
        """Run BM25 search on German-tokenized query."""
        tokens = self.bm25_tokenizer.tokenize(query_text)
        if not tokens:
            return []
        query_tokens = bm25s.tokenize(
            [" ".join(tokens)], stopwords=None, stemmer=None,
        )
        results, scores = self.bm25_retriever.retrieve(query_tokens, k=top_k)
        return [
            (int(idx), float(s))
            for idx, s in zip(results[0], scores[0]) if s > 0
        ]

    def _semantic_search(self, query_text: str, top_k: int = SEMANTIC_TOP_K) -> list[tuple[int, float]]:
        """Run semantic search."""
        if not self.use_semantic:
            return []
        self._load_embed_model()
        query_emb = self.embed_model.encode(
            [query_text], normalize_embeddings=True
        ).astype(np.float32)
        scores, indices = self.faiss_index.search(query_emb, top_k)
        return [
            (int(idx), float(s))
            for idx, s in zip(indices[0], scores[0]) if idx >= 0 and s > 0
        ]

    def _direct_citation_lookup(self, citations: list[str]) -> list[tuple[int, float]]:
        """Look up citations directly from the corpus, with variant matching.

        Tries exact match first, then strips qualifiers (lit, Ziff, etc.)
        to find partial matches.
        """
        import re
        results = []
        seen = set()

        for cite in citations:
            # Exact match
            doc_id = self.citation_to_doc.get(cite)
            if doc_id is not None and doc_id not in seen:
                seen.add(doc_id)
                results.append((doc_id, 100.0))
                continue

            # Generate variants by stripping lit/Ziff qualifiers
            # "Art. 221 Abs. 1 lit. b StPO" → try "Art. 221 Abs. 1 StPO", "Art. 221 StPO"
            if cite.startswith("Art."):
                # Strip lit/Ziff/Bst and try
                variant = re.sub(r'\s+(?:lit|Ziff|Bst)\.\s*\S+', '', cite)
                if variant != cite:
                    doc_id = self.citation_to_doc.get(variant)
                    if doc_id is not None and doc_id not in seen:
                        seen.add(doc_id)
                        results.append((doc_id, 90.0))

                # Try without Abs too (parent article)
                m = re.match(r'Art\.\s*(\d+[a-z]?)\s+(?:(?:Abs|lit|Ziff|Bst|al|cpv)\.\s*\S+\s+)*([A-Z][A-Za-z]+)', cite)
                if m:
                    parent = f"Art. {m.group(1)} {m.group(2)}"
                    # Find all corpus citations under this parent
                    for corp_cite, corp_id in self.citation_to_doc.items():
                        if corp_cite.startswith(f"Art. {m.group(1)} ") and corp_cite.endswith(m.group(2)) and corp_id not in seen:
                            seen.add(corp_id)
                            results.append((corp_id, 80.0))

        return results

    @timed
    def process_query(self, query_en: str, query_id: str = "0") -> set[str]:
        """Process a single query through the full pipeline."""
        print(f"\n{'─'*60}")
        print(f"  Q{query_id}: {query_en[:100]}...")
        start = time.perf_counter()

        # ── B1: Query Analysis + Translation ─────────────────────────
        qp = self.query_processor.process(query_en)
        query_de = qp["query_de"]
        estimated_count = qp["estimated_count"]

        if query_de:
            print(f"  DE: {query_de[:80]}...")
        if qp.get("claude_analysis", {}).get("legal_area"):
            print(f"  Area: {qp['claude_analysis']['legal_area']}")
        print(f"  Estimated citations: {estimated_count}")

        # Unload translator if sequential
        if self.single_gpu_sequential and self.translator:
            self.translator.unload()

        # ── B2: Multi-signal Retrieval ───────────────────────────────
        signal_lists = {}

        # Direct citation lookup
        if qp["explicit_citations"]:
            direct = self._direct_citation_lookup(qp["explicit_citations"])
            if direct:
                signal_lists["direct_citation"] = direct
                print(f"  Direct lookup: {len(direct)} exact matches")

        # BM25 with all query variants
        for signal_name, query_text in qp["bm25_queries"]:
            bm25_results = self._bm25_search(query_text)
            if bm25_results:
                signal_lists[signal_name] = bm25_results

        # BM25 on HyDE text
        if qp["hyde_text"]:
            hyde_bm25 = self._bm25_search(qp["hyde_text"])
            if hyde_bm25:
                signal_lists["bm25_hyde"] = hyde_bm25

        # Semantic search
        if self.use_semantic:
            for i, sq in enumerate(qp["semantic_queries"]):
                sem_results = self._semantic_search(sq)
                if sem_results:
                    if i == 0:
                        signal_lists["semantic_en"] = sem_results
                    elif i == 1:
                        signal_lists["semantic_de"] = sem_results
                    else:
                        signal_lists["semantic_hyde"] = sem_results

            if self.single_gpu_sequential:
                self._unload_embed_model()

        print(f"  Retrieval signals: {list(signal_lists.keys())}")

        # ── B2b: Expand parent citations with Claude's identified provisions ─
        query_parents = list(qp.get("query_parent_citations", []))
        if qp.get("claude_analysis"):
            analysis = qp["claude_analysis"]

            # Claude explicitly identified provisions (highest value)
            for prov in analysis.get("relevant_provisions", []):
                from utils import ARTICLE_PATTERN as AP
                m = AP.search(prov)
                if m:
                    p = f"Art. {m.group(1)} {m.group(2)}"
                    if p not in query_parents:
                        query_parents.append(p)

            # Claude identified BGE decisions
            for bge in analysis.get("relevant_bge", []):
                from utils import BGE_PATTERN as BP
                m = BP.search(bge)
                if m:
                    p = f"BGE {m.group(1)} {m.group(2)} {m.group(3)}"
                    if p not in query_parents:
                        query_parents.append(p)

            # Also extract from key_concepts as fallback
            if analysis.get("key_concepts"):
                from utils import ARTICLE_PATTERN, BGE_PATTERN, DOCKET_PATTERN
                for concept in analysis["key_concepts"]:
                    for m in ARTICLE_PATTERN.finditer(concept):
                        p = f"Art. {m.group(1)} {m.group(2)}"
                        if p not in query_parents:
                            query_parents.append(p)
                    for m in BGE_PATTERN.finditer(concept):
                        p = f"BGE {m.group(1)} {m.group(2)} {m.group(3)}"
                        if p not in query_parents:
                            query_parents.append(p)

        if query_parents:
            print(f"  Graph seed parents: {query_parents[:10]}{'...' if len(query_parents) > 10 else ''}")

        # ── B2c: Direct article injection from Claude's identified provisions ─
        # For each provision, do TARGETED lookup: exact match + Abs. 1/2/3 variants only
        seen_article_ids = set()
        if query_parents:
            import re
            provision_articles = []
            for parent in query_parents:
                if not parent.startswith("Art."):
                    continue
                m = re.match(r'Art\.\s*(\d+[a-z]?(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)?)\s+(\S+)', parent)
                if not m:
                    continue
                art_num, code = m.group(1), m.group(2)
                # Try exact match first (e.g. "Art. 467 ZGB")
                exact = f"Art. {art_num} {code}"
                doc_id = self.citation_to_doc.get(exact)
                if doc_id is not None and doc_id not in seen_article_ids:
                    seen_article_ids.add(doc_id)
                    provision_articles.append((doc_id, 100.0))
                # Try common paragraph variants
                for abs_n in ["1", "2", "3", "1bis", "2bis"]:
                    variant = f"Art. {art_num} Abs. {abs_n} {code}"
                    doc_id = self.citation_to_doc.get(variant)
                    if doc_id is not None and doc_id not in seen_article_ids:
                        seen_article_ids.add(doc_id)
                        provision_articles.append((doc_id, 90.0))

            if provision_articles:
                existing = signal_lists.get("direct_citation", [])
                existing_ids = {d for d, _ in existing}
                new_articles = [(d, s) for d, s in provision_articles if d not in existing_ids]
                signal_lists["direct_citation"] = existing + new_articles
                print(f"  Provision lookup: {len(new_articles)} new articles from {len([p for p in query_parents if p.startswith('Art.')])} provisions")

        # ── B3: Graph Expansion ──────────────────────────────────────
        if self.use_graph and self.graph_retriever:
            # Combine all retrieval scores for PPR weighting
            all_scored = []
            for sig_list in signal_lists.values():
                all_scored.extend(sig_list)

            # Deduplicate: keep highest score per doc
            best_scores = {}
            for doc_id, score in all_scored:
                if doc_id not in best_scores or score > best_scores[doc_id]:
                    best_scores[doc_id] = score
            seed_scored = sorted(best_scores.items(), key=lambda x: -x[1])

            candidate_doc_ids = [d for d, _ in seed_scored[:200]]

            # Get top-confidence docs for sibling expansion
            confirmed_doc_ids = [d for d, _ in seed_scored[:30]]

            graph_signals = self.graph_retriever.get_all_signals(
                seed_scored=seed_scored[:40],
                candidate_doc_ids=candidate_doc_ids,
                confirmed_doc_ids=confirmed_doc_ids,
                query_parent_citations=query_parents,
                ppr_alpha=PPR_ALPHA,
                ppr_top_k=GRAPH_PPR_TOP_K,
                coupling_top_k=30,
                community_max=COMMUNITY_EXPAND_MAX,
                sibling_max=20,
            )

            for name, ranked in graph_signals.items():
                if ranked:
                    signal_lists[name] = ranked

            print(f"  After graph: {sum(1 for v in graph_signals.values() if v)} graph signals added")

        # ── B4: Cross-signal boost + Weighted RRF Fusion ─────────────
        content_sigs = [s for s in signal_lists if s.startswith("bm25") or s.startswith("semantic")]
        graph_sigs = [s for s in signal_lists if s in ("citation_seeds", "ppr", "coupling", "siblings")]
        signal_lists = cross_signal_boost(signal_lists, content_sigs, graph_sigs, boost_factor=3.0)
        fused = weighted_rrf(signal_lists, k=RRF_K)

        # Get top candidates with text
        candidates = []
        seen = set()
        for doc_idx, rrf_score in fused[:RERANK_TOP_K]:
            if 0 <= doc_idx < len(self.corpus) and doc_idx not in seen:
                seen.add(doc_idx)
                row = self.corpus.iloc[doc_idx]
                candidates.append({
                    "doc_id": doc_idx,
                    "citation": row["citation"],
                    "text": row["text"],
                    "rrf_score": rrf_score,
                })

        # Ensure directly-injected articles are in candidate pool for reranking
        for doc_idx in seen_article_ids:
            if doc_idx not in seen and 0 <= doc_idx < len(self.corpus):
                seen.add(doc_idx)
                row = self.corpus.iloc[doc_idx]
                candidates.append({
                    "doc_id": doc_idx,
                    "citation": row["citation"],
                    "text": row["text"],
                    "rrf_score": 0.5,
                })

        print(f"  Fused candidates: {len(candidates)}")

        # ── B5: Cross-encoder Reranking ──────────────────────────────
        if self.use_reranker and candidates:
            if self.reranker is None:
                self.reranker = Reranker()
                self.reranker.load()

            reranker_input = [
                (c["doc_id"], c["text"][:1024], c["rrf_score"]) for c in candidates
            ]
            reranked = self.reranker.rerank(query_en, reranker_input)

            # Update candidates with reranker scores
            reranked_candidates = []
            for doc_id, text, reranker_score in reranked:
                # Find original candidate to preserve citation
                citation = self.corpus.iloc[doc_id]["citation"]
                reranked_candidates.append({
                    "doc_id": doc_id,
                    "citation": citation,
                    "text": text,
                    "reranker_score": reranker_score,
                })
            candidates = reranked_candidates[:FINAL_TOP_K * 2]  # Keep more for Claude

            if self.single_gpu_sequential:
                self.reranker.unload()
                self.reranker = None

            print(f"  After reranking: {len(candidates)}")

        # ── B6: Claude Batch Verification ────────────────────────────
        if self.use_claude and self.claude_agent and candidates:
            verify_batch = candidates[:40]  # Top 40 candidates (2 Claude calls)

            # Prepare for batch verification (split into batches of ~20)
            batch_size = 20
            all_verified = []

            for batch_start in range(0, len(verify_batch), batch_size):
                batch = verify_batch[batch_start:batch_start + batch_size]
                batch_input = [
                    (c["citation"], c["text"][:300]) for c in batch
                ]
                verification = self.claude_agent.batch_verify(query_en, batch_input)

                for c, v in zip(batch, verification):
                    c["claude_score"] = v["score"]
                    all_verified.append(c)

            # Sort by Claude score (desc), then reranker score
            all_verified.sort(key=lambda c: (-c.get("claude_score", 0), -c.get("reranker_score", c.get("rrf_score", 0))))
            candidates = all_verified

            verified_count = sum(1 for c in candidates if c.get("claude_score", 0) >= 5)
            print(f"  Claude verified: {verified_count} with score >= 5")

        # ── B7: Expansion Decision ───────────────────────────────────
        confirmed_citations = [
            c["citation"] for c in candidates
            if c.get("claude_score", c.get("reranker_score", c.get("rrf_score", 0))) >= 5
        ]

        if self.use_claude and self.claude_agent and len(confirmed_citations) < estimated_count * 0.6:
            legal_area = qp.get("claude_analysis", {}).get("legal_area", "")
            expansion = self.claude_agent.expansion_decision(
                query_en, confirmed_citations, legal_area
            )

            if expansion.get("needs_expansion") and expansion.get("additional_queries_de"):
                print(f"  Expansion: {expansion.get('gap_description', '')[:60]}...")
                for extra_query in expansion["additional_queries_de"][:3]:
                    extra_bm25 = self._bm25_search(extra_query)
                    if extra_bm25:
                        # Add new candidates from expansion
                        for doc_id, score in extra_bm25[:20]:
                            if doc_id not in seen and 0 <= doc_id < len(self.corpus):
                                seen.add(doc_id)
                                row = self.corpus.iloc[doc_id]
                                candidates.append({
                                    "doc_id": doc_id,
                                    "citation": row["citation"],
                                    "text": row["text"],
                                    "rrf_score": score * 0.5,  # Lower weight for expansion
                                    "source": "expansion",
                                })

                # Graph sibling expansion on confirmed candidates
                if self.use_graph and self.graph_retriever:
                    confirmed_doc_ids = [
                        c["doc_id"] for c in candidates
                        if c.get("claude_score", 0) >= 6
                    ]
                    if confirmed_doc_ids:
                        siblings = self.graph_retriever.sibling_expansion(confirmed_doc_ids)
                        for doc_id, score in siblings:
                            if doc_id not in seen and 0 <= doc_id < len(self.corpus):
                                seen.add(doc_id)
                                row = self.corpus.iloc[doc_id]
                                candidates.append({
                                    "doc_id": doc_id,
                                    "citation": row["citation"],
                                    "text": row["text"],
                                    "rrf_score": score,
                                    "source": "sibling_expansion",
                                })

                print(f"  After expansion: {len(candidates)} total candidates")

        # ── B8: Adaptive Threshold ───────────────────────────────────
        # Determine final citation set using adaptive count

        # Score distribution for elbow detection
        score_key = "claude_score" if self.use_claude else "reranker_score" if self.use_reranker else "rrf_score"
        scores_desc = sorted(
            [c.get(score_key, c.get("rrf_score", 0)) for c in candidates],
            reverse=True
        )

        # Score elbow
        elbow = find_score_elbow(scores_desc, min_count=8, max_count=50)

        # Claude count estimate
        if self.use_claude and self.claude_agent:
            claude_count = self.claude_agent.estimate_citation_count(query_en, scores_desc)
        else:
            claude_count = estimated_count

        # Adaptive count
        final_count = adaptive_citation_count(
            claude_estimate=claude_count,
            score_elbow=elbow,
            val_calibrated_threshold=25,  # Default; tuned in step17
        )
        print(f"  Threshold: elbow={elbow}, claude={claude_count}, final={final_count}")

        # Select citations
        # Sort by best available score
        candidates.sort(key=lambda c: -(
            c.get("claude_score", 0) * 10 +
            c.get("reranker_score", c.get("rrf_score", 0))
        ))

        final_citations = set()

        # First: include provision-matched articles from Claude's legal analysis
        # These are statutory provisions identified by legal expertise — always relevant
        # Cap at 40 to avoid precision collapse
        injected = 0
        for doc_id in sorted(seen_article_ids):
            if injected >= 40:
                break
            if 0 <= doc_id < len(self.corpus):
                final_citations.add(self.corpus.iloc[doc_id]["citation"])
                injected += 1

        # Also always include Art. 100 Abs. 1 BGG (appears in 80%+ of gold sets)
        if "Art. 100 Abs. 1 BGG" in self.citation_to_doc:
            final_citations.add("Art. 100 Abs. 1 BGG")

        # Second: include high-confidence Claude-verified citations
        for c in candidates:
            if c.get("claude_score", 0) >= 6:
                final_citations.add(c["citation"])

        # Then fill up to final_count with next-best candidates
        for c in candidates:
            if len(final_citations) >= final_count:
                break
            if c["citation"] not in final_citations:
                # Include if score is above minimum threshold
                score = c.get("claude_score", c.get("reranker_score", c.get("rrf_score", 0)))
                if self.use_claude and score < 3:
                    continue
                if self.use_reranker and not self.use_claude and score < RERANKER_THRESHOLD:
                    continue
                final_citations.add(c["citation"])

        # Fallback: if too few, fill with top candidates regardless
        if len(final_citations) < 8:
            for c in candidates:
                final_citations.add(c["citation"])
                if len(final_citations) >= 15:
                    break

        # Filter out E. A/B/C/D citations (section headers, rarely gold)
        import re
        filtered_citations = set()
        for cite in final_citations:
            # Remove docket citations ending in "E. A", "E. B", "E. C", "E. D"
            # These are Sachverhalt/Faits section headers, not numbered considerations
            if re.search(r'E\.\s*[A-D]\.?$', cite):
                continue
            filtered_citations.add(cite)
        final_citations = filtered_citations

        elapsed = time.perf_counter() - start
        print(f"  Final: {len(final_citations)} citations ({elapsed:.1f}s)")
        return final_citations

    def cleanup(self):
        """Unload all models."""
        self._unload_embed_model()
        if self.reranker:
            self.reranker.unload()
            self.reranker = None
        if self.translator:
            self.translator.unload()
            self.translator = None
        clear_gpu()


def _detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Detect query and ID column names."""
    q_col = next((c for c in ["query", "question", "text"] if c in df.columns), None)
    id_col = next((c for c in ["query_id", "question_id", "id", "qid"] if c in df.columns), None)
    if q_col is None:
        raise ValueError(f"Cannot find query column in {df.columns.tolist()}")
    if id_col is None:
        df["query_id"] = df.index.astype(str)
        id_col = "query_id"
    return q_col, id_col


@timed
def run_pipeline(mode: str = "val", use_claude: bool = True, use_graph: bool = True,
                 use_reranker: bool = True):
    """Run the full competition pipeline."""
    # Check prerequisites
    if not CORPUS_PARQUET.exists():
        print("  *** corpus.parquet not found. Run step02_build_corpus.py first. ***")
        return
    if not BM25_INDEX_DIR.exists():
        print("  *** BM25 index not found. Run step03_bm25_index.py first. ***")
        return

    has_faiss = (FAISS_INDEX_DIR / "index.faiss").exists()

    pipeline = CompetitionPipeline(
        use_claude=use_claude,
        use_graph=use_graph,
        use_semantic=has_faiss,
        use_reranker=use_reranker and has_faiss,
        single_gpu_sequential=True,
    )

    pipeline.load_all()

    # Run on val
    if mode in ("val", "both"):
        if VAL_CSV.exists():
            print(f"\n{'='*60}")
            print("  Running on val.csv")
            print(f"{'='*60}")

            val_df = pd.read_csv(VAL_CSV)
            q_col, id_col = _detect_columns(val_df)

            predictions = {}
            for _, row in val_df.iterrows():
                qid = str(row[id_col])
                query = row[q_col]
                predictions[qid] = pipeline.process_query(query, qid)

            print(f"\n{'='*60}")
            print("  Validation Results")
            print(f"{'='*60}")
            evaluate_predictions(predictions, str(VAL_CSV), verbose=True)

            # Save val predictions
            rows = []
            for qid, cites in predictions.items():
                rows.append({"query_id": qid, "predicted_citations": ";".join(sorted(cites))})
            val_out = PROJECT_DIR / "submission_val.csv"
            pd.DataFrame(rows).to_csv(val_out, index=False)
            print(f"\nVal predictions saved to {val_out}")
        else:
            print("  val.csv not found, skipping validation")

    # Run on test
    if mode in ("test", "both"):
        if TEST_CSV.exists():
            print(f"\n{'='*60}")
            print("  Running on test.csv")
            print(f"{'='*60}")

            test_df = pd.read_csv(TEST_CSV)
            q_col, id_col = _detect_columns(test_df)

            predictions = {}
            for _, row in test_df.iterrows():
                qid = str(row[id_col])
                query = row[q_col]
                predictions[qid] = pipeline.process_query(query, qid)

            # Save submission
            rows = []
            for qid, cites in predictions.items():
                rows.append({"query_id": qid, "predicted_citations": ";".join(sorted(cites))})
            sub_out = PROJECT_DIR / "submission.csv"
            pd.DataFrame(rows).to_csv(sub_out, index=False)
            print(f"\nSubmission saved to {sub_out}")
        else:
            print("  test.csv not found")

    pipeline.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Competition Pipeline")
    parser.add_argument("--mode", choices=["val", "test", "both"], default="val",
                        help="Run on val, test, or both")
    parser.add_argument("--no-claude", action="store_true", help="Disable Claude")
    parser.add_argument("--no-graph", action="store_true", help="Disable graph retrieval")
    parser.add_argument("--no-reranker", action="store_true", help="Disable cross-encoder reranking")
    args = parser.parse_args()

    print("=" * 70)
    print("  Step 13: Competition Pipeline")
    print("=" * 70)

    run_pipeline(
        mode=args.mode,
        use_claude=not args.no_claude,
        use_graph=not args.no_graph,
        use_reranker=not args.no_reranker,
    )


if __name__ == "__main__":
    main()
