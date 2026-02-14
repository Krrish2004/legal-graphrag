"""Step 15: Package artifacts for Kaggle dataset upload.

Creates three directories ready for Kaggle dataset upload:
1. legal-graphrag-indices/ — BM25, FAISS, citation graph, communities
2. legal-graphrag-models/ — All HF model weights
3. legal-graphrag-data/ — Competition data + corpus.parquet

Run: python step15_package_for_kaggle.py
"""

import json
import shutil
import sys
from pathlib import Path

from config import (
    ARTIFACTS_DIR, MODELS_DIR, PROJECT_DIR,
    BM25_INDEX_DIR, FAISS_INDEX_DIR,
    CORPUS_PARQUET, CITATION_TO_ID_JSON,
    CITATION_GRAPH_PICKLE, COMMUNITY_ASSIGNMENTS_JSON,
    COURT_CSV, LAWS_CSV, TRAIN_CSV, VAL_CSV, TEST_CSV,
    KAGGLE_DATASET_INDICES, KAGGLE_DATASET_MODELS, KAGGLE_DATASET_DATA,
)
from utils import timed


def get_dir_size(path: Path) -> int:
    """Get total size of a directory in bytes."""
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def copy_if_exists(src: Path, dst: Path, name: str = ""):
    """Copy file/directory if it exists."""
    if not src.exists():
        print(f"  SKIP (not found): {name or src.name}")
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)

    if dst.is_dir():
        size = get_dir_size(dst)
    else:
        size = dst.stat().st_size
    print(f"  OK: {name or src.name} ({size/1e6:.0f} MB)")
    return True


@timed
def package_indices():
    """Package pre-built indices for Kaggle."""
    out_dir = PROJECT_DIR / "kaggle_upload" / KAGGLE_DATASET_INDICES
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nPackaging indices → {out_dir}")
    copy_if_exists(BM25_INDEX_DIR, out_dir / "bm25_index", "BM25 index")
    copy_if_exists(FAISS_INDEX_DIR, out_dir / "faiss_index", "FAISS index")
    copy_if_exists(CITATION_GRAPH_PICKLE, out_dir / "citation_graph.pickle", "Citation graph")
    copy_if_exists(COMMUNITY_ASSIGNMENTS_JSON, out_dir / "community_assignments.json", "Communities")
    copy_if_exists(CORPUS_PARQUET, out_dir / "corpus.parquet", "Corpus")
    copy_if_exists(CITATION_TO_ID_JSON, out_dir / "citation_to_id.json", "Citation mapping")

    # Create dataset metadata
    metadata = {
        "title": "Legal GraphRAG Indices",
        "id": f"YOUR_USERNAME/{KAGGLE_DATASET_INDICES}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(out_dir / "dataset-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    total = get_dir_size(out_dir)
    print(f"  Total: {total/1e9:.1f} GB")


@timed
def package_models():
    """Package HF model weights for Kaggle."""
    out_dir = PROJECT_DIR / "kaggle_upload" / KAGGLE_DATASET_MODELS
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nPackaging models → {out_dir}")
    if MODELS_DIR.exists():
        for model_dir in sorted(MODELS_DIR.iterdir()):
            if model_dir.is_dir():
                copy_if_exists(model_dir, out_dir / model_dir.name, model_dir.name)
    else:
        print("  *** Models directory not found. Run step05 first. ***")

    metadata = {
        "title": "Legal GraphRAG Models",
        "id": f"YOUR_USERNAME/{KAGGLE_DATASET_MODELS}",
        "licenses": [{"name": "Apache-2.0"}],
    }
    with open(out_dir / "dataset-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    total = get_dir_size(out_dir)
    print(f"  Total: {total/1e9:.1f} GB")


@timed
def package_data():
    """Package competition data for Kaggle."""
    out_dir = PROJECT_DIR / "kaggle_upload" / KAGGLE_DATASET_DATA
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nPackaging data → {out_dir}")
    for csv_path in [COURT_CSV, LAWS_CSV, TRAIN_CSV, VAL_CSV, TEST_CSV]:
        copy_if_exists(csv_path, out_dir / csv_path.name, csv_path.name)

    metadata = {
        "title": "Legal GraphRAG Competition Data",
        "id": f"YOUR_USERNAME/{KAGGLE_DATASET_DATA}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(out_dir / "dataset-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    total = get_dir_size(out_dir)
    print(f"  Total: {total/1e9:.1f} GB")


def print_upload_instructions():
    """Print instructions for uploading to Kaggle."""
    print(f"\n{'='*60}")
    print("  Upload Instructions")
    print(f"{'='*60}")
    print()
    print("  1. Install Kaggle CLI: pip install kaggle")
    print("  2. Set up API key: ~/.kaggle/kaggle.json")
    print("  3. Update 'YOUR_USERNAME' in dataset-metadata.json files")
    print("  4. Upload each dataset:")
    print()
    upload_dir = PROJECT_DIR / "kaggle_upload"
    for child in sorted(upload_dir.iterdir()):
        if child.is_dir():
            print(f"     kaggle datasets create -p {child}")
    print()
    print("  5. After upload, update paths in step16_kaggle_notebook.py")
    print("     to match your Kaggle dataset paths.")


def main():
    print("=" * 70)
    print("  Step 15: Package for Kaggle")
    print("=" * 70)

    package_indices()
    package_models()
    package_data()
    print_upload_instructions()


if __name__ == "__main__":
    main()
