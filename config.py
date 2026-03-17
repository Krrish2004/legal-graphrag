"""Central configuration for the Hybrid GraphRAG Legal Retrieval pipeline."""

from pathlib import Path

# ── Project Paths ──────────────────────────────────────────────────────────
PROJECT_DIR = Path("/home/krrish/Desktop/Project/legal")
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
BM25_INDEX_DIR = ARTIFACTS_DIR / "bm25_index"
FAISS_INDEX_DIR = ARTIFACTS_DIR / "faiss_index"

# Competition data (must be downloaded manually from Kaggle)
TRAIN_CSV = PROJECT_DIR / "train.csv"
VAL_CSV = PROJECT_DIR / "val.csv"
TEST_CSV = PROJECT_DIR / "test.csv"
LAWS_CSV = PROJECT_DIR / "laws_de.csv"
COURT_CSV = PROJECT_DIR / "court_considerations.csv"
SAMPLE_SUBMISSION_CSV = PROJECT_DIR / "sample_submission.csv"

# Built artifacts
CORPUS_PARQUET = ARTIFACTS_DIR / "corpus.parquet"
CITATION_TO_ID_JSON = ARTIFACTS_DIR / "citation_to_id.json"
CITATION_GRAPH_PICKLE = ARTIFACTS_DIR / "citation_graph.pickle"
COMMUNITY_ASSIGNMENTS_JSON = ARTIFACTS_DIR / "community_assignments.json"

# ── Model Names (HuggingFace) ─────────────────────────────────────────────
BGE_M3_MODEL = "BAAI/bge-m3"
BGE_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-en-de"
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"

# Local model cache directory (for offline use on Kaggle)
MODELS_DIR = ARTIFACTS_DIR / "models"

# ── Retrieval Hyperparameters ──────────────────────────────────────────────
BM25_TOP_K = 100
SEMANTIC_TOP_K = 100
GRAPH_PPR_TOP_K = 50
COMMUNITY_EXPAND_MAX = 20
RERANK_TOP_K = 300       # candidates sent to reranker
FINAL_TOP_K = 50          # after reranking

RRF_K = 60                # reciprocal rank fusion constant
PPR_ALPHA = 0.40          # personalized PageRank damping (lower = more graph exploration)
LEIDEN_RESOLUTIONS = [1.0, 0.5, 0.1]  # hierarchical community levels

# ── Embedding ──────────────────────────────────────────────────────────────
EMBED_BATCH_SIZE = 256
EMBED_MAX_SEQ_LENGTH = 256
EMBED_CHECKPOINT_INTERVAL = 100_000   # save every N docs
EMBED_DTYPE = "float16"

# ── Reranker ───────────────────────────────────────────────────────────────
RERANKER_THRESHOLD = 0.5  # minimum reranker score to keep
RERANKER_BATCH_SIZE = 4

# ── LLM ────────────────────────────────────────────────────────────────────
LLM_VERIFICATION_THRESHOLD = 5  # minimum score (0-10) to include citation
LLM_MAX_NEW_TOKENS = 256
LLM_TEMPERATURE = 0.1

# ── BM25 ───────────────────────────────────────────────────────────────────
# German stopwords (common list)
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
    "diesem", "jener", "jene", "jenes", "jenen", "jenem",
    "welcher", "welche", "welches", "welchen", "welchem",
    "alle", "allem", "allen", "aller", "alles",
    "andere", "anderem", "anderen", "anderer", "anderes",
    "keine", "keinem", "keinen", "keiner", "keines", "kein",
    "mehr", "zwischen", "unter", "gegen", "vom", "beim",
    "also", "bereits", "dabei", "dann", "dort", "etwa",
    "gar", "ganz", "hin", "immer", "jetzt", "jedoch",
    "muss", "nichts", "nämlich", "seit", "solche", "sowie",
    "weil", "wurden", "bereits", "deren", "dessen", "dazu",
    "daher", "somit", "insbesondere", "gemäss", "gemäß",
    "bzw", "vgl",
}

# ── Kaggle-Specific ────────────────────────────────────────────────────────
KAGGLE_DATASET_INDICES = "legal-graphrag-indices"
KAGGLE_DATASET_MODELS = "legal-graphrag-models"
KAGGLE_DATASET_DATA = "legal-graphrag-data"
KAGGLE_PER_QUERY_TIMEOUT = 900  # 15 minutes per query
