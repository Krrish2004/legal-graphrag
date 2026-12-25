<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/banner-dark.webp">
  <img alt="Legal GraphRAG: Ask in English, get the Swiss citations that exist, mostly from German text." src=".github/images/banner-light.webp" width="100%">
</picture>

# Legal GraphRAG

Search that takes a legal question in English and finds the right Swiss citations (statutes and court decisions) in about **2.47 million** passages written mostly in German.

The language model only scores candidates that retrieval has already found in the corpus. It never writes a citation itself, so it cannot invent one.

[Paper (IJECS, 2026)](https://doi.org/10.18535/ijecs/v15i03.5461) · [Architecture notes](ARCHITECTURE.md) · [Paper source](paper/main.tex)

## Results

Macro F1 on the 10-query validation set of the Kaggle competition *LLM Agentic Legal Information Retrieval*:

| System | Macro F1 |
|---|---:|
| BM25 keyword search only | 0.327 |
| Full pipeline | **0.691** |

Ten queries is a small set, so read these as validation figures and not as a guarantee on new questions. The paper has the ablation study.

## How it works

```mermaid
flowchart LR
  Q[English question] --> T[Translate to German, draft likely citations]
  T --> B[BM25]
  T --> S[BGE-M3 and FAISS]
  T --> G[Citation graph]
  B --> F[Rank fusion]
  S --> F
  G --> F
  F --> R[Cross-encoder reranker]
  R --> V[LLM checks each candidate]
  V --> A[Citations that exist]
```

1. **Query processing.** Translate the question to German, extract the legal concepts and draft hypothetical citations to search with.
2. **Retrieval.** Combine BM25 with German stemming, BGE-M3 embeddings, and graph signals (Personalized PageRank, Leiden communities, co-citation) using Reciprocal Rank Fusion, then rerank with BGE-reranker-v2-m3.
3. **Verification.** Qwen2.5-7B scores each candidate, and an adaptive threshold decides how many citations to return.

## Run it

You need Python, a CUDA GPU and the competition files from Kaggle (`train.csv`, `val.csv`, `test.csv`, `laws_de.csv`, `court_considerations.csv`) in the project folder. The data is not redistributed here.

```bash
git clone https://github.com/Krrish2004/legal-graphrag.git
cd legal-graphrag
pip install torch pandas numpy faiss-gpu bm25s PyStemmer igraph leidenalg sentence-transformers transformers
```

The steps are numbered and each one uses the output of the one before.

| Step | What it does |
|---|---|
| `step01` to `step03` | Explore the data, build the corpus and the BM25 index |
| `step04_baseline_bm25.py` | Score the keyword-only baseline |
| `step05` to `step07` | Download the models, embed the corpus (5 to 14 hours), test semantic retrieval |
| `step08` to `step10` | Build the citation graph, find communities, test graph retrieval |
| `step11` and `step12` | Test the reranker and the LLM stage |
| `step13_full_pipeline.py` | Run and score the whole pipeline |
| `step14` to `step17` | Tune thresholds, package for Kaggle, measure each component |

Paths, model names and thresholds are all in [`config.py`](config.py).

## Cite

K. Choudhary, T. Kandoi and S. Patel, "Hybrid GraphRAG for Cross-Lingual Legal Citation Retrieval: A Multi-Signal Fusion Approach for Swiss Legal Information Systems," *IJECS*, 2026. [doi.org/10.18535/ijecs/v15i03.5461](https://doi.org/10.18535/ijecs/v15i03.5461)
