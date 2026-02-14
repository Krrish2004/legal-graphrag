# GraphRAG Architecture for Swiss Legal Citation Retrieval
## Kaggle Competition: LLM Agentic Legal Information Retrieval

---

## Competition Summary

- **Task**: Given English legal questions, retrieve Swiss legal citations (statutes + court decisions, mostly in German)
- **Metric**: Macro F1 (citation-level, per-query, then averaged)
- **Constraints**: Kaggle offline notebook, 12-hour runtime, T4x2 (32GB VRAM) or P100 (16GB)
- **Data**: ~2.47M court considerations + laws corpus (German), 40 English test queries
- **Key Challenge**: Cross-lingual (EN→DE) retrieval with exact citation string matching

---

## Research Papers Informing This Architecture

### Core GraphRAG Papers
| Paper | Key Contribution | Relevance |
|-------|-----------------|-----------|
| **GraphRAG** (Edge et al., 2024) — Microsoft | Knowledge graph + Leiden community detection + local/global search | Foundation architecture: entity extraction, community summaries, dual-mode retrieval |
| **LightRAG** (Guo et al., 2024) — EMNLP 2025 | Dual-level retrieval (entity + relationship), incremental updates, 30% faster | Cost-efficient alternative; skip expensive community summarization |
| **HippoRAG** (Gutierrez et al., 2024) — NeurIPS 2024 | Personalized PageRank on KG, brain-inspired, 20% better multi-hop | PPR-based ranking of citation nodes; cross-passage knowledge integration |
| **RAPTOR** (Sarthi et al., 2024) — ICLR 2024 | Recursive tree of summaries via clustering | Hierarchical summarization of legal document clusters |
| **FastGraphRAG** (Circlemind, 2024) | PPR + concise entity descriptions, 27x faster | Practical speed for large legal corpora |
| **LazyGraphRAG** (Microsoft, 2024) | 99.9% cheaper indexing, deferred LLM use | Feasible for 12-hour Kaggle constraint |
| **DRIFT Search** (Microsoft, 2024) | Hybrid local+global via 3-phase process | Bridges broad legal context with specific provisions |
| **KAG** (OpenSPG, 2024) | 4-layer graph (attribute, KG, document, community) | Professional domain design for legal systems |

### Legal-Specific Papers
| Paper | Key Contribution | Relevance |
|-------|-----------------|-----------|
| **LEXam** (Fan et al., 2025) — ICLR 2026 | 4,886 Swiss law exam questions, EN+DE | Source dataset for competition training data |
| **SAT-Graph RAG** (De Martim, 2025) | Temporal versioning of legal norms in graph | Point-in-time legal provision retrieval |
| **Swiss Criticality Prediction** (Stern et al., 2025) — ACL | Citation-based decision influence prediction | Citation pattern analysis for Swiss law |
| **LEXTREME** (Niklaus et al., 2023) — EMNLP | 11 datasets, 24 languages, Swiss citation extraction | Baseline models and Swiss legal NLP ecosystem |
| **MultiLegalPile** (Niklaus et al., 2024) — ACL Outstanding | 689GB multilingual legal corpus, Legal-XLM-R | Pre-trained legal language models |
| **GerDaLIR** (Wrzalik, 2021) | German legal IR benchmark, 123K queries | BM25 + neural reranking baselines for German legal text |
| **SCALE** (Niklaus et al., 2024) — ICLR | Swiss cross-lingual legal IR benchmark | Direct precedent: EN→DE legal retrieval, macro-F1 evaluation |

### Retrieval & Cross-Lingual Papers
| Paper | Key Contribution | Relevance |
|-------|-----------------|-----------|
| **BGE M3-Embedding** (Chen et al., 2024) — ACL | Dense + sparse + multi-vector, 100+ languages, 8192 tokens | Best multilingual embedding for hybrid retrieval |
| **Jina-ColBERT-v2** (2024) — EMNLP MRL | Multilingual late interaction, 8192 tokens | Long-context cross-lingual retrieval |
| **HybridRAG** (Sarmah et al., 2024) — ICAIF | Vector + Graph retrieval combined | Validated hybrid approach outperforms either alone |
| **Blended RAG** (IBM, 2024) | BM25 + Dense + Sparse three-way retrieval | Three-way retrieval is optimal |
| **Legal Citation Prediction** (Han et al., 2024) | Benchmark: domain embeddings + reranker best | Confirms multi-stage pipeline necessity |
| **Joint Legal Citation via Heterogeneous Graph** (Wendlinger, 2025) | GNN link prediction on citation graphs | Graph topology signals improve citation prediction |

### Competition-Winning Approaches (COLIEE)
| Team | Approach | Result |
|------|----------|--------|
| **TQM** (COLIEE 2024 Task 1, 1st) | BM25_ngram → semantic retrieval → LightGBM L2R | Best fusion strategy |
| **NOWJ** (COLIEE 2025 Task 2, 1st) | BM25 → BGE-M3 + LLM2Vec + monoT5 reranking → QwQ-32B | Multi-signal reranking |
| **UQLegalAI** (COLIEE 2025 Task 1, 2nd) | CaseLink GNN on citation graph + LLM embeddings | Graph + embeddings fusion |

---

## Proposed Architecture: Hybrid GraphRAG for Swiss Legal Citation Retrieval

### High-Level Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    OFFLINE PREPROCESSING (Pre-Kaggle)            │
│                                                                  │
│  ┌──────────┐   ┌──────────────┐   ┌───────────────────────┐   │
│  │ Parse     │──→│ Build Citation│──→│ Leiden Community      │   │
│  │ Citations │   │ Graph        │   │ Detection (Hierarchy) │   │
│  └──────────┘   └──────────────┘   └───────────────────────┘   │
│                                                                  │
│  ┌──────────┐   ┌──────────────┐   ┌───────────────────────┐   │
│  │ BM25     │   │ Embed Corpus │   │ Community Summary     │   │
│  │ Index    │   │ (BGE-M3)     │   │ Generation (LLM)      │   │
│  └──────────┘   └──────────────┘   └───────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    ONLINE INFERENCE (Kaggle 12hr)                │
│                                                                  │
│  English Query                                                   │
│       │                                                          │
│       ▼                                                          │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ STAGE 1: Query Processing                                │    │
│  │  • Translate EN → DE (LLM or model)                      │    │
│  │  • Extract key legal concepts/entities                    │    │
│  │  • Generate hypothetical citations (HyDE-style)          │    │
│  └────────────────────┬────────────────────────────────────┘    │
│                       │                                          │
│       ┌───────────────┼───────────────┐                         │
│       ▼               ▼               ▼                         │
│  ┌─────────┐   ┌──────────┐   ┌──────────────┐                 │
│  │ BM25    │   │ Semantic │   │ Graph        │                 │
│  │ Retrieval│   │ Retrieval│   │ Traversal   │                 │
│  │ (DE+EN) │   │ (BGE-M3) │   │ (PPR/Local) │                 │
│  └────┬────┘   └────┬─────┘   └──────┬───────┘                 │
│       │              │                │                          │
│       └──────────────┼────────────────┘                         │
│                      ▼                                           │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ STAGE 2: Candidate Fusion & Reranking                    │    │
│  │  • Reciprocal Rank Fusion (RRF) of all retrieval signals │    │
│  │  • Cross-encoder reranking (multilingual)                │    │
│  │  • Graph-based co-citation boosting                      │    │
│  └────────────────────┬────────────────────────────────────┘    │
│                       │                                          │
│                       ▼                                          │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ STAGE 3: Agentic LLM Verification & Expansion           │    │
│  │  • LLM scores citation relevance (0-10)                  │    │
│  │  • Graph neighbor expansion (cited-by / cites)           │    │
│  │  • Adaptive threshold: predict # citations per query     │    │
│  │  • Final citation set assembly                           │    │
│  └────────────────────┬────────────────────────────────────┘    │
│                       │                                          │
│                       ▼                                          │
│              submission.csv                                      │
└─────────────────────────────────────────────────────────────────┘
```

---

### Stage 0: Offline Preprocessing (Do Before Kaggle Submission)

#### 0A. Citation Graph Construction
```
Input: court_considerations.csv (~2.47M rows) + laws_de.csv
Output: Citation knowledge graph (NetworkX/igraph pickle)

1. Parse all citation strings as graph nodes
2. Extract cross-references within text:
   - Regex patterns for "BGE xxx", "Art. xxx", case docket numbers
   - Build edges: document_A → cites → document_B
3. Add metadata: legal area, year, language, decision type (BGE/non-BGE)
4. Result: Heterogeneous graph with ~2.5M+ nodes, edges from citation links
```

**Tools**: igraph + leidenalg, regex parsing

#### 0B. Community Detection (Leiden Algorithm)
```
1. Run Hierarchical Leiden on citation graph
2. Produce 3-4 levels of communities:
   - Level 0: Fine-grained clusters (~5-20 related provisions/decisions)
   - Level 1: Legal sub-topics (~50-200 items)
   - Level 2: Legal areas (contract law, family law, criminal law, etc.)
   - Level 3: Macro areas
3. Store community assignments per node
```

#### 0C. Community Summarization (Run Locally Before Kaggle)
```
For each Level 1-2 community:
  - Sample representative texts from member nodes
  - Use local Qwen2.5-7B (or any local LLM) to generate 2-3 sentence summary
  - Store as community_summaries.json
  - This runs on YOUR machine, not on Kaggle — take as long as needed
```

#### 0D. BM25 Index
```
1. Tokenize German legal texts with SnowballStemmer("german")
2. Build bm25s index over all corpus documents
3. Save index to disk (~compressed pickle)
```

**Tools**: bm25s + PyStemmer

#### 0E. Embedding Index
```
1. Encode all corpus documents with BGE-M3 (or Jina v2 German)
   - Batch processing: ~2.47M docs, chunk to fit 8192 tokens
   - Store dense embeddings in FAISS index
   - Optionally store sparse (lexical) embeddings too
2. Save FAISS index to disk
```

**Tools**: sentence-transformers, FAISS

---

### Stage 1: Query Processing

#### 1A. Query Translation (EN → DE)
```python
# Option A: Use the LLM to translate
prompt = f"Translate this legal question to German: {query}"
query_de = llm.generate(prompt)

# Option B: Use a dedicated translation model (e.g., Helsinki-NLP/opus-mt-en-de)
# Lighter weight, faster, but may miss legal nuance
```

**Rationale**: The corpus is German; translating queries improves BM25 lexical matching. Keep original English for semantic search (BGE-M3 handles cross-lingual natively).

#### 1B. Legal Entity/Concept Extraction
```python
# Use LLM to extract key legal concepts
prompt = """Extract the key legal concepts, areas of law, and any
specific legal provisions mentioned in this question:
Question: {query}
Output: JSON with fields: concepts, legal_area, specific_provisions"""
```

#### 1C. Hypothetical Citation Generation (HyDE-style)
```python
# Generate hypothetical answer with citations to improve retrieval
prompt = """You are a Swiss law expert. For this question, what Swiss
legal provisions and court decisions would be most relevant?
List likely citation patterns (e.g., "Art. X ZGB", "BGE XXX II XXX").
Question: {query}"""
hypothetical_citations = llm.generate(prompt)
```

---

### Stage 2: Multi-Signal Retrieval

#### 2A. BM25 Retrieval
```python
# Search with both original EN query and translated DE query
results_en = bm25_index.search(tokenize(query_en), top_k=100)
results_de = bm25_index.search(tokenize(query_de), top_k=100)
results_hyde = bm25_index.search(tokenize(hypothetical_citations), top_k=50)
```

#### 2B. Semantic Retrieval (BGE-M3)
```python
# BGE-M3 handles cross-lingual natively
query_embedding = model.encode(query_en)  # English query
results_dense = faiss_index.search(query_embedding, top_k=100)

# Also search with German translation
query_de_embedding = model.encode(query_de)
results_dense_de = faiss_index.search(query_de_embedding, top_k=100)
```

#### 2C. Graph-Based Retrieval
```python
# Method 1: Personalized PageRank from seed nodes
# Seed nodes = citations found by BM25/semantic retrieval
seed_nodes = get_top_candidates(results_bm25 + results_dense)
ppr_scores = personalized_pagerank(graph, seed_nodes, alpha=0.85)
graph_results = rank_by_ppr(ppr_scores, top_k=50)

# Method 2: Community-based retrieval
# Find which communities the seed nodes belong to
communities = get_communities(seed_nodes)
# Retrieve all members of those communities
community_members = expand_communities(communities, max_per_community=20)

# Method 3: Co-citation expansion
# If doc A and doc B are both retrieved, and doc C cites both → boost doc C
co_citation_boost = compute_co_citation_scores(seed_nodes, graph)
```

#### 2D. Candidate Fusion (Reciprocal Rank Fusion)
```python
def reciprocal_rank_fusion(result_lists, k=60):
    """Combine multiple ranked lists into a single ranking."""
    scores = defaultdict(float)
    for result_list in result_lists:
        for rank, doc_id in enumerate(result_list):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])

# Fuse all retrieval signals
all_results = [
    results_bm25_en, results_bm25_de, results_bm25_hyde,
    results_dense_en, results_dense_de,
    graph_ppr_results, community_results, co_citation_results
]
fused_candidates = reciprocal_rank_fusion(all_results)[:200]
```

---

### Stage 3: Reranking & Agentic Verification

#### 3A. Cross-Encoder Reranking
```python
# Use a multilingual cross-encoder for fine-grained scoring
# Options: ms-marco-MiniLM-L-12-v2, BGE-reranker-v2-m3
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
pairs = [(query_en, doc_text) for doc_text in candidate_texts]
rerank_scores = reranker.predict(pairs)
reranked = sort_by_score(fused_candidates, rerank_scores)[:50]
```

#### 3B. LLM-Based Agentic Verification
```python
# For each top candidate, use LLM to verify relevance
for citation, text in top_50_candidates:
    prompt = f"""Given this legal question: {query}

    Is this Swiss legal source relevant?
    Citation: {citation}
    Text excerpt: {text[:500]}

    Rate relevance 0-10 and explain briefly."""

    score = llm.generate(prompt)  # Parse score from response

    # If score >= threshold, include in final set
```

#### 3C. Graph Neighbor Expansion (Agentic Step)
```python
# For high-confidence citations, check graph neighbors
for citation in high_confidence_set:
    neighbors = graph.neighbors(citation)
    for neighbor in neighbors:
        # Quick LLM check: is this neighbor also relevant?
        if quick_relevance_check(query, neighbor):
            expanded_set.add(neighbor)
```

#### 3D. Adaptive Threshold Selection
```python
# The competition rewards variable citation counts per query
# Train a simple model on validation data to predict optimal count
# Or use LLM to estimate complexity:
prompt = f"""How many Swiss legal citations would a thorough answer
to this question require? (estimate 1-20): {query}"""
estimated_count = llm.generate(prompt)

# Apply threshold to get final citation set
final_citations = select_top_n(all_scored_candidates, n=estimated_count)
```

---

### Technology Stack (100% Local — No External APIs)

All models run locally on Kaggle T4x2 (32GB VRAM total) or P100 (16GB VRAM).

| Component | Tool | Size | VRAM | Rationale |
|-----------|------|------|------|-----------|
| **Graph Library** | igraph + leidenalg | — | CPU/RAM | Fast Leiden community detection, handles 2.5M+ nodes |
| **Graph Storage** | NetworkX → igraph | — | CPU/RAM | Easy build API, fast computation |
| **BM25** | bm25s + PyStemmer (German) | — | CPU/RAM | Fastest Python BM25, native German stemming |
| **Embeddings** | BGE-M3 (BAAI/bge-m3) | 568M params | ~2 GB | Cross-lingual dense+sparse+multi-vector, 8192 tokens |
| **Vector Store** | FAISS (faiss-gpu) | — | ~1 GB | GPU-accelerated ANN search |
| **Reranker** | BGE-reranker-v2-m3 | 568M params | ~2 GB | Multilingual cross-encoder, strong on BEIR |
| **LLM** | Qwen2.5-7B-Instruct (GPTQ-INT4) | 7B params | ~5 GB | Most quantization-resilient, good multilingual, German |
| **Translation** | Helsinki-NLP/opus-mt-en-de | 298M params | ~1 GB | Lightweight EN→DE, no LLM overhead |
| **Orchestration** | Custom Python | — | — | Full control over pipeline |

#### VRAM Budget (T4x2 = 32 GB across 2 GPUs)

```
GPU 0 (16 GB):
  BGE-M3 embedder         ~2 GB
  BGE-reranker-v2-m3      ~2 GB
  FAISS index              ~1 GB
  opus-mt-en-de            ~1 GB
  Headroom                ~10 GB
                          ------
  Total                   ~6 GB  ← comfortable

GPU 1 (16 GB):
  Qwen2.5-7B GPTQ-INT4    ~5 GB
  KV cache (at inference)  ~3 GB
  Headroom                 ~8 GB
                          ------
  Total                   ~8 GB  ← comfortable

System RAM (32 GB):
  igraph citation graph    ~2-4 GB
  BM25 index               ~1-2 GB
  FAISS CPU fallback        ~2 GB
  DataFrames (corpus)       ~4-6 GB
  Python overhead           ~2 GB
                           ------
  Total                   ~11-16 GB ← fits
```

#### Single GPU Fallback (P100 = 16 GB)

If only 1 GPU: load models sequentially instead of in parallel.
1. Load BGE-M3 → encode query → unload
2. Load reranker → score candidates → unload
3. Load Qwen2.5-7B → verify/score → unload

Or use a smaller LLM: **Qwen2.5-3B-Instruct** (FP16, ~6 GB) or **Phi-3-mini-4k** (3.8B, ~8 GB FP16).

---

### Time Budget (12-hour Kaggle Runtime)

| Phase | Description |
|-------|-------------|
| **Load pre-built indices** | Load graph, BM25 index, FAISS index from Kaggle datasets |
| **Load local models** | Load BGE-M3, reranker, Qwen2.5-7B from Kaggle datasets |
| **Per-query inference** | Full pipeline per query (40 queries total) |
| **Buffer** | Safety margin for unexpected slowdowns |

**Critical optimization**: Pre-build ALL indices (graph, BM25, FAISS) on your local machine and upload as Kaggle datasets. The 12-hour runtime is spent entirely on model loading + inference. No index building during submission.

---

### Why GraphRAG Wins Here

1. **Citation networks ARE graphs**: Swiss law is a dense citation network. Cases cite statutes, statutes reference other statutes, cases cite other cases. This is inherently graph-structured data.

2. **Multi-hop reasoning**: Legal questions often require finding a chain: Question → Legal concept → Statute → Interpreting case → Specific consideration. Graph traversal naturally follows these chains.

3. **Community structure = Legal areas**: Leiden communities naturally cluster related provisions (e.g., all family law provisions, all contract law cases). This enables targeted retrieval within the right legal domain.

4. **Co-citation signals**: If two provisions are frequently cited together in court decisions, they're likely relevant to the same legal question. This signal is invisible to flat vector search.

5. **Personalized PageRank**: Starting from seed nodes (initial retrieval hits), PPR spreads activation to find the most authoritative and well-connected citations — analogous to how a lawyer would trace legal references.

6. **Adaptive retrieval depth**: The graph structure lets you control how deep to search. Simple questions need 1-hop retrieval; complex questions need 2-3 hops through the citation network.

---

### Key Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| **12-hour timeout** | Pre-build all indices; batch LLM calls; set per-query timeout |
| **Cross-lingual gap** | BGE-M3 handles cross-lingual natively; also translate queries to DE |
| **Citation string mismatch** | Only output exact strings from corpus; never generate citations with LLM |
| **Graph too large for memory** | Use igraph (C-based, memory efficient); prune graph to top 500K nodes |
| **LLM hallucination** | LLM only scores/verifies; never generates citation strings |
| **Overfitting to small val set** | Use training data patterns; cross-validate on train splits |
| **Legal disagreement in labels** | Return more citations than fewer; optimize threshold on val set |

---

### Files to Prepare for Kaggle Upload (All Local, No Internet)

**Kaggle Dataset 1: Pre-built Indices** (~5-10 GB)
1. `citation_graph.pickle` — igraph graph with community assignments
2. `bm25_index/` — bm25s index (tokenized + scored)
3. `faiss_index/` — FAISS index + citation-to-ID mapping
4. `community_summaries.json` — Community summaries (generated locally with Qwen2.5)

**Kaggle Dataset 2: Local Model Weights** (~10-15 GB)
5. `models/bge-m3/` — BAAI/bge-m3 weights (downloaded from HuggingFace)
6. `models/bge-reranker-v2-m3/` — Reranker weights
7. `models/qwen2.5-7b-instruct-gptq-int4/` — Quantized LLM
8. `models/opus-mt-en-de/` — Helsinki-NLP translation model

**Kaggle Dataset 3: Competition Data** (~2.5 GB)
9. `laws_de.csv` + `court_considerations.csv` — Retrieval corpus
10. `train.csv` + `val.csv` + `test.csv` — Competition splits

All model weights are downloaded once to your local machine, then uploaded to Kaggle as private datasets. Set `TRANSFORMERS_OFFLINE=1` and `HF_HUB_OFFLINE=1` in the notebook.

---

### References

**GraphRAG Core:**
- Edge et al. (2024). "From Local to Global: A Graph RAG Approach to Query-Focused Summarization." arXiv:2404.16130
- Guo et al. (2024). "LightRAG: Simple and Fast Retrieval-Augmented Generation." arXiv:2410.05779
- Gutierrez et al. (2024). "HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs." NeurIPS 2024
- Sarthi et al. (2024). "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval." ICLR 2024
- Peng et al. (2024). "Graph Retrieval-Augmented Generation: A Survey." arXiv:2408.08921
- Han et al. (2025). "RAG vs. GraphRAG: A Systematic Evaluation." arXiv:2502.11371

**Legal-Specific:**
- Fan et al. (2025). "LEXam: Benchmarking Legal Reasoning on 340 Law Exams." arXiv:2505.12864
- De Martim et al. (2025). "SAT-Graph RAG for Legal Norms." arXiv:2505.00039
- Stern et al. (2025). "From Citations to Criticality." ACL 2025. arXiv:2410.13460
- Niklaus et al. (2023). "LEXTREME." EMNLP 2023. arXiv:2301.13126
- Niklaus et al. (2024). "MultiLegalPile." ACL 2024. arXiv:2306.02069
- Niklaus et al. (2024). "One Law, Many Languages (SCALE)." ICLR 2024. arXiv:2306.09237
- Wrzalik & Krechel (2021). "GerDaLIR." NLLP 2021
- Wendlinger et al. (2025). "Joint Legal Citation Prediction via Heterogeneous Graph." arXiv:2506.22165
- Han et al. (2024). "Evaluating LLM-based Approaches to Legal Citation Prediction." arXiv:2412.06272

**Retrieval & Cross-Lingual:**
- Chen et al. (2024). "BGE M3-Embedding." ACL 2024
- Sarmah et al. (2024). "HybridRAG." ICAIF 2024. arXiv:2408.04948
- Sawarkar et al. (2024). "Blended RAG." arXiv:2404.07220
- Khattab & Zaharia (2020). "ColBERT." SIGIR 2020
- Singh et al. (2025). "Agentic RAG: A Survey." arXiv:2501.09136

**Competition Solutions:**
- TQM Team (2024). COLIEE 2024 Task 1 Winner. arXiv:2404.00947
- NOWJ Team (2025). COLIEE 2025 Task 2 Winner. arXiv:2509.08025
- UQLegalAI (2025). COLIEE 2025 Task 1 2nd Place. arXiv:2505.20743
