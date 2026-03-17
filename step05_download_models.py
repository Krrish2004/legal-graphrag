"""Step 05: Download all HuggingFace models locally.

Downloads sequentially, verifies each loads properly.
Models are saved to artifacts/models/ for offline use on Kaggle.

Run: python step05_download_models.py
"""

import os
import sys
from pathlib import Path

from config import (
    BGE_M3_MODEL, BGE_RERANKER_MODEL, TRANSLATION_MODEL,
    LLM_MODEL, MODELS_DIR,
)
from utils import timed, clear_gpu


@timed
def download_bge_m3():
    """Download BGE-M3 embedding model."""
    save_path = MODELS_DIR / "bge-m3"
    if save_path.exists() and any(save_path.iterdir()):
        print(f"  BGE-M3 already exists at {save_path}")
        return

    print(f"Downloading {BGE_M3_MODEL}...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(BGE_M3_MODEL)
    model.save(str(save_path))
    print(f"  Saved to {save_path}")

    # Verify
    print("  Verifying load...")
    model = SentenceTransformer(str(save_path))
    test_emb = model.encode(["test"])
    print(f"  OK — embedding dim: {test_emb.shape[1]}")
    del model
    clear_gpu()


@timed
def download_bge_reranker():
    """Download BGE reranker model."""
    save_path = MODELS_DIR / "bge-reranker-v2-m3"
    if save_path.exists() and any(save_path.iterdir()):
        print(f"  BGE reranker already exists at {save_path}")
        return

    print(f"Downloading {BGE_RERANKER_MODEL}...")
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(BGE_RERANKER_MODEL)
    model.save(str(save_path))
    print(f"  Saved to {save_path}")

    # Verify
    print("  Verifying load...")
    model = CrossEncoder(str(save_path))
    scores = model.predict([("test query", "test document")])
    print(f"  OK — sample score: {scores}")
    del model
    clear_gpu()


@timed
def download_translation_model():
    """Download Helsinki-NLP/opus-mt-en-de translation model."""
    save_path = MODELS_DIR / "opus-mt-en-de"
    if save_path.exists() and any(save_path.iterdir()):
        print(f"  Translation model already exists at {save_path}")
        return

    print(f"Downloading {TRANSLATION_MODEL}...")
    from transformers import MarianMTModel, MarianTokenizer
    tokenizer = MarianTokenizer.from_pretrained(TRANSLATION_MODEL)
    model = MarianMTModel.from_pretrained(TRANSLATION_MODEL)
    tokenizer.save_pretrained(str(save_path))
    model.save_pretrained(str(save_path))
    print(f"  Saved to {save_path}")

    # Verify
    print("  Verifying load...")
    tokenizer = MarianTokenizer.from_pretrained(str(save_path))
    model = MarianMTModel.from_pretrained(str(save_path))
    inputs = tokenizer("What is the legal basis?", return_tensors="pt")
    outputs = model.generate(**inputs)
    translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  OK — 'What is the legal basis?' → '{translated}'")
    del model, tokenizer
    clear_gpu()


@timed
def download_llm():
    """Download Qwen2.5-7B-Instruct GPTQ-Int4."""
    save_path = MODELS_DIR / "qwen2.5-7b-instruct-gptq-int4"
    if save_path.exists() and any(save_path.iterdir()):
        print(f"  LLM already exists at {save_path}")
        return

    print(f"Downloading {LLM_MODEL}...")
    print("  This is ~4.5GB, may take a while...")
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    tokenizer.save_pretrained(str(save_path))
    print("  Tokenizer saved.")

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        device_map="auto",
        torch_dtype="auto",
    )
    model.save_pretrained(str(save_path))
    print(f"  Saved to {save_path}")

    # Verify
    print("  Verifying load...")
    del model
    clear_gpu()
    model = AutoModelForCausalLM.from_pretrained(
        str(save_path),
        device_map="auto",
        torch_dtype="auto",
    )
    inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=10)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  OK — sample output: '{text[:100]}'")
    del model, tokenizer
    clear_gpu()


def main():
    print("=" * 70)
    print("  Step 05: Download HuggingFace Models")
    print("=" * 70)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Download sequentially (limited VRAM)
    download_bge_m3()
    download_bge_reranker()
    download_translation_model()
    download_llm()

    # Print summary
    print(f"\n{'='*70}")
    print("  All models downloaded!")
    print(f"{'='*70}")

    total_size = 0
    for child in MODELS_DIR.iterdir():
        if child.is_dir():
            size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
            print(f"  {child.name}: {size/1e9:.1f} GB")
            total_size += size
    print(f"  Total: {total_size/1e9:.1f} GB")


if __name__ == "__main__":
    main()
