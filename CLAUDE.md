# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hybrid GraphRAG system for the Kaggle "LLM Agentic Legal Information Retrieval" competition. Given English legal questions, retrieve Swiss legal citations (statutes + court decisions) from a mostly-German corpus (~2.47M court considerations + laws, some French/Italian). Evaluated on **Macro F1** (citation-level, per-query averaged).

**Target environment:** Local laptop — we submit a CSV only (no Kaggle notebook). Pipeline runs locally with full internet and local GPU.

## Running the Pipeline

Steps are numbered and must run sequentially (each depends on prior artifacts):

```bash
python step01_explore_data.py          # EDA on competition CSVs
python step02_build_corpus.py          # → artifacts/corpus.parquet, citation_to_id.json
python step03_bm25_index.py            # → artifacts/bm25_index/
python step04_baseline_bm25.py         # BM25-only baseline, prints Macro F1 on val.csv
python step05_download_models.py       # Download HF models → artifacts/models/
python step06_embed_corpus.py          # BGE-M3 embeddings → artifacts/faiss_index/ (5-14h)
python step07_semantic_retrieval.py    # Semantic + BM25 RRF fusion eval
python step08_citation_graph.py        # → artifacts/citation_graph.pickle
python step09_community_detection.py   # → artifacts/community_assignments.json
python step10_graph_retrieval.py       # PPR + community + co-citation eval
python step11_reranker.py              # Cross-encoder reranking eval
python step12_llm_pipeline.py          # Translation + HyDE + LLM verification eval
python step13_full_pipeline.py         # Full end-to-end pipeline eval
python step14_optimize_thresholds.py   # Grid search over hyperparameters
python step15_package_for_kaggle.py    # Package artifacts into 3 Kaggle datasets
python step16_kaggle_notebook.py       # Generate self-contained Kaggle submission script
```

To quickly test with existing artifacts: `python step04_baseline_bm25.py` (BM25 only) or `python step13_full_pipeline.py` (full pipeline).

## Architecture

**Three-stage retrieval pipeline:**

1. **Query Processing** — Translate EN→DE (opus-mt-en-de), extract legal concepts (LLM), generate hypothetical citations (HyDE)
2. **Multi-Signal Retrieval + Fusion** — BM25 (bm25s + German stemming) + Semantic (BGE-M3 + FAISS) + Graph (Personalized PageRank, community expansion, co-citation boosting) → Reciprocal Rank Fusion → Cross-encoder reranking (BGE-reranker-v2-m3)
3. **LLM Verification** — Qwen2.5-7B-GPTQ-Int4 scores citation relevance, graph neighbor expansion, adaptive threshold for citation count

**Key design rule:** LLM only scores/verifies — never generates citation strings. Only exact strings from the corpus are output.

## Key Files

- `config.py` — All paths, model names, hyperparameters. Single source of truth for tunable constants (top-K values, RRF k, PPR alpha, thresholds, batch sizes).
- `utils.py` — Citation regex parsing (BGE_PATTERN, DOCKET_PATTERN, ARTICLE_PATTERN), GPU cleanup, timing decorator, text helpers.
- `evaluation.py` — Competition metric: `compute_macro_f1()`. Citations are semicolon-separated in ground truth.

## Artifacts Directory

Pre-built artifacts live in `artifacts/`. Large files — corpus.parquet (1.3GB), BM25 index (1.3GB), citation_graph.pickle (44MB), models (2.5GB+). FAISS index is built by step06 (the longest-running step, with checkpoint recovery every 100K docs).

## Dependencies

Core: `torch`, `pandas`, `numpy`, `faiss-gpu`, `bm25s`, `PyStemmer`, `igraph`, `leidenalg`, `sentence-transformers`, `transformers`. No requirements.txt exists — install individually.

## Competition Data

| File | Description |
|------|-------------|
| `train.csv` | Training queries (**non-English**) with gold citations from LEXam (CC BY 4.0). Does NOT match test distribution. |
| `val.csv` | 10 English validation queries with gold citations. Matches test distribution. |
| `test.csv` | 40 English test queries (no labels). 20 public LB / 20 private LB. |
| `laws_de.csv` | Retrieval corpus: Swiss federal law snippets (German), keyed by canonical citation string. |
| `court_considerations.csv` | Retrieval corpus: ~2.47M court considerations (German/French/Italian), keyed by canonical citation string. |

## Citation Format & Submission Rules

**Citation families:**
- Federal law articles: `Art. 1 ZGB`, `Art. 117 StGB`
- Law paragraphs: `Art. 11 Abs. 2 OR`, `Art. 45 Abs. 2 AHVG` — when paragraphs exist, the full-article form (e.g. `Art. 11 OR`) is NOT a valid gold citation
- Leading federal court decisions: `BGE 116 Ia 56 E 1.`, `BGE 145 II 32 E. 3.1`
- Non-leading decisions (docket-style): `5A_800/2019 E 2.`, `2C_123/2020 E 1.2.3`

**Critical rules:**
- Only citations exactly matching strings in `laws_de.csv` / `court_considerations.csv` are scored as correct. Never LLM-generate citation strings.
- Each row in the corpus is a distinct retrievable unit — even if multiple rows come from the same decision, they are separate citations.
- Submission column is `predicted_citations` (semicolon-separated). Order within a row doesn't matter.
- Variable citation count per query is expected and should be optimized.
- "Gold citations" are high-quality references but not infallible — legal disagreement is inherent to the domain.

`utils.py` has canonical regex patterns: `BGE_PATTERN`, `DOCKET_PATTERN`, `ARTICLE_PATTERN`.

## Deployment

Running locally — no Kaggle notebook constraints. Steps 15-16 (Kaggle packaging/notebook generation) are not needed. The final output is `submission.csv` produced by `step13_full_pipeline.py` (or whichever step generates predictions on `test.csv`).
