"""Step 06: Embed entire corpus with BGE-M3 and build FAISS index.

Long-running: ~5-14 hours on RTX 4050 for 2.47M docs.
Checkpoints every 100K docs for crash recovery.

Produces:
    - artifacts/faiss_index/embeddings.npy (fp16)
    - artifacts/faiss_index/index.faiss (FAISS IndexFlatIP)
    - artifacts/faiss_index/doc_ids.npy

Run: python step06_embed_corpus.py
"""

import os
import sys
import time

import faiss
import numpy as np
import pandas as pd
import torch

from config import (
    CORPUS_PARQUET, FAISS_INDEX_DIR, MODELS_DIR,
    EMBED_BATCH_SIZE, EMBED_MAX_SEQ_LENGTH, EMBED_CHECKPOINT_INTERVAL,
    BGE_M3_MODEL,
)
from utils import timed, clear_gpu, get_device


def get_model_path() -> str:
    """Get BGE-M3 model path (local or HF hub)."""
    local = MODELS_DIR / "bge-m3"
    if local.exists() and any(local.iterdir()):
        return str(local)
    return BGE_M3_MODEL


@timed
def embed_corpus():
    """Embed all corpus documents with BGE-M3."""
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Load corpus
    print("Loading corpus...")
    corpus = pd.read_parquet(CORPUS_PARQUET)
    texts = corpus["text"].tolist()
    doc_ids = corpus["doc_id"].values
    n_docs = len(texts)
    print(f"  {n_docs:,} documents to embed")

    # Check for existing checkpoint
    checkpoint_path = FAISS_INDEX_DIR / "embeddings_checkpoint.npy"
    checkpoint_meta = FAISS_INDEX_DIR / "checkpoint_progress.txt"
    start_idx = 0
    embeddings = None

    if checkpoint_path.exists() and checkpoint_meta.exists():
        print("  Found checkpoint, resuming...")
        embeddings = np.load(checkpoint_path)
        start_idx = int(checkpoint_meta.read_text().strip())
        print(f"  Resuming from index {start_idx:,} ({start_idx*100/n_docs:.1f}%)")

    # Load model (GPU required, fp16 for speed)
    device = get_device()  # raises if no CUDA
    print(f"Loading BGE-M3 from {get_model_path()}... (on {device})")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(get_model_path(), device=str(device))
    model.half()  # fp16 for ~2.5x speedup on RTX 4050
    model.max_seq_length = EMBED_MAX_SEQ_LENGTH
    embed_dim = model.get_sentence_embedding_dimension()
    print(f"  Embedding dimension: {embed_dim}")

    # Initialize embeddings array
    if embeddings is None:
        embeddings = np.zeros((n_docs, embed_dim), dtype=np.float16)

    # Embed in batches
    batch_size = EMBED_BATCH_SIZE
    total_batches = (n_docs - start_idx + batch_size - 1) // batch_size
    t0 = time.time()

    for batch_idx in range(0, n_docs - start_idx, batch_size):
        actual_idx = start_idx + batch_idx
        batch_end = min(actual_idx + batch_size, n_docs)
        batch_texts = texts[actual_idx:batch_end]

        # Encode
        with torch.no_grad():
            batch_emb = model.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        embeddings[actual_idx:batch_end] = batch_emb.astype(np.float16)

        # Progress
        done = batch_end
        elapsed = time.time() - t0
        rate = (done - start_idx) / elapsed if elapsed > 0 else 0
        eta = (n_docs - done) / rate if rate > 0 else 0

        if (batch_idx // batch_size) % 20 == 0 or batch_end == n_docs:
            print(
                f"  {done:,}/{n_docs:,} "
                f"({100*done/n_docs:.1f}%) "
                f"rate={rate:.0f} docs/s "
                f"ETA={eta/3600:.1f}h"
            )

        # Checkpoint
        if done % EMBED_CHECKPOINT_INTERVAL < batch_size and done > start_idx:
            print(f"  Saving checkpoint at {done:,}...")
            np.save(checkpoint_path, embeddings)
            checkpoint_meta.write_text(str(done))

    # Cleanup model
    del model
    clear_gpu()

    # Save final embeddings
    print("\nSaving embeddings...")
    emb_path = FAISS_INDEX_DIR / "embeddings.npy"
    np.save(emb_path, embeddings)
    np.save(FAISS_INDEX_DIR / "doc_ids.npy", doc_ids)
    print(f"  Saved embeddings: {emb_path.stat().st_size / 1e9:.2f} GB")

    # Build FAISS index
    print("Building FAISS IndexFlatIP...")
    embeddings_f32 = embeddings.astype(np.float32)
    index = faiss.IndexFlatIP(embed_dim)
    index.add(embeddings_f32)
    faiss.write_index(index, str(FAISS_INDEX_DIR / "index.faiss"))
    print(f"  FAISS index: {index.ntotal:,} vectors")

    # Cleanup checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    if checkpoint_meta.exists():
        checkpoint_meta.unlink()

    print("\nEmbedding complete!")
    return index


def main():
    print("=" * 70)
    print("  Step 06: Embed Corpus with BGE-M3")
    print("=" * 70)
    embed_corpus()


if __name__ == "__main__":
    main()
