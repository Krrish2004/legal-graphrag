#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Generate enhanced figures using PaperBanana
#
# Prerequisites:
#   1. cd /Users/krrishchoudhary/Desktop/PaperBanana
#   2. cp configs/model_config.template.yaml configs/model_config.yaml
#   3. Edit configs/model_config.yaml — add your API key(s)
#   4. pip install -r requirements.txt
#   5. Then run this script from the paper/ directory
# ═══════════════════════════════════════════════════════════════════════════════

PAPERBANANA="/Users/krrishchoudhary/Desktop/PaperBanana"
OUTDIR="$(dirname "$0")/figures"

echo "=== Generating Architecture Diagram with PaperBanana ==="

python3 "$PAPERBANANA/skill/run.py" \
  --content "$(cat <<'CONTENT'
We propose a hybrid Graph Retrieval-Augmented Generation (GraphRAG) system for cross-lingual legal citation retrieval. The system has three main stages:

Stage 1 - Query Processing: An English legal query enters the pipeline and undergoes four parallel processes: (a) EN-to-DE Translation using Helsinki-NLP/opus-mt-en-de and Claude, (b) Legal Concept Extraction via LLM analysis to identify legal area, key concepts, and relevant provisions, (c) HyDE Generation to create a hypothetical German legal answer, and (d) Citation Regex Parsing to extract any explicit citations from the query text.

Stage 2 - Multi-Signal Retrieval and Fusion: The processed query variants feed into five retrieval signals: BM25 Retrieval with German stemming, Semantic Retrieval using BGE-M3 embeddings with FAISS indexing, Graph Retrieval using Personalized PageRank and Leiden community expansion on a citation knowledge graph, Co-Citation Boosting, and Sibling Expansion (other considerations from the same parent case). All signals are combined via Weighted Reciprocal Rank Fusion (RRF, k=60) with per-signal weights. The fused candidates then pass through Cross-Encoder Reranking using BGE-reranker-v2-m3.

Stage 3 - LLM Verification and Assembly: Top candidates are scored for relevance by Qwen2.5-7B-Instruct (score 0-10). High-confidence citations trigger Graph Neighbor Expansion for second-hop retrieval. An Adaptive Threshold mechanism combines LLM estimate, score elbow detection, and validation-calibrated thresholds to determine the optimal number of citations per query. Finally, Citation Assembly and Filtering produces the submission.csv output.

Offline components include: Corpus (2.47M documents), BM25 Index, FAISS Index (BGE-M3 embeddings), Citation Graph (igraph), and Leiden Communities. The model stack includes BGE-M3 (568M), BGE-reranker-v2-m3, Opus-MT-en-de, and Qwen2.5-7B-GPTQ-Int4.
CONTENT
)" \
  --caption "System architecture of the Hybrid GraphRAG pipeline for Swiss legal citation retrieval. The pipeline processes English legal queries through three stages: query processing (translation, concept extraction, HyDE), multi-signal retrieval with weighted RRF fusion and cross-encoder reranking, and LLM verification with adaptive citation count estimation." \
  --task diagram \
  --aspect-ratio "3:2" \
  --max-critic-rounds 3 \
  --output "$OUTDIR/fig_architecture_paperbanana.png"

echo ""
echo "=== Generating Signal Flow Diagram ==="

python3 "$PAPERBANANA/skill/run.py" \
  --content "$(cat <<'CONTENT'
A retrieval signal fusion diagram showing how 12+ heterogeneous signals are combined using Weighted Reciprocal Rank Fusion.

Content-based signals (left column):
- BM25 German Translation (weight 2.0)
- BM25 Machine Translation (weight 1.5)
- BM25 Query Variants x3 (weight 1.2-0.8)
- BM25 Legal Concepts (weight 1.0)
- BM25 HyDE Text (weight 1.0)
- Semantic English (weight 1.2)
- Semantic German (weight 1.2)
- Semantic HyDE (weight 0.8)

Graph-based signals (right column):
- Personalized PageRank (weight 0.8)
- HITS Hub/Authority (weight 0.5)
- Bibliographic Coupling (weight 0.6)
- Leiden Community Members (weight 0.3)
- Sibling Expansion (weight 1.5)

Special signals:
- Direct Citation Lookup (weight 3.0)
- Citation Seeds (weight 4.0)
- Cross-Signal Boost (weight 5.0) - applied when a document appears in BOTH content and graph signals

All signals feed into: score(d) = sum over signals of w_s / (k + rank + 1), with k=60.
The fusion produces a ranked list of 300 candidates for cross-encoder reranking.
CONTENT
)" \
  --caption "Weighted Reciprocal Rank Fusion combining 12+ retrieval signals. Content-based signals (BM25, semantic) and graph-based signals (PPR, community, coupling) are combined with per-signal weights. Cross-signal boosting rewards documents found by both signal families." \
  --task diagram \
  --aspect-ratio "16:9" \
  --max-critic-rounds 2 \
  --output "$OUTDIR/fig_fusion_paperbanana.png"

echo ""
echo "Done! Check $OUTDIR/ for generated figures."
echo "To use in the paper, replace fig_architecture.pdf with fig_architecture_paperbanana.png"
