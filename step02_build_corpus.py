"""Step 02: Build unified corpus from court considerations + laws.

Produces:
    - artifacts/corpus.parquet (doc_id, citation, text, source, parent_case)
    - artifacts/citation_to_id.json (citation string → doc_id)

Run: python step02_build_corpus.py
"""

import json
import sys

import pandas as pd

from config import (
    COURT_CSV, LAWS_CSV, CORPUS_PARQUET, CITATION_TO_ID_JSON, ARTIFACTS_DIR,
)
from utils import parse_citation_to_parent, clean_legal_text, timed


@timed
def load_court_considerations() -> pd.DataFrame:
    """Load court_considerations.csv."""
    print("Loading court_considerations.csv...")
    df = pd.read_csv(COURT_CSV)
    print(f"  Loaded {len(df):,} rows")
    df["source"] = "court"
    return df


@timed
def load_laws() -> pd.DataFrame:
    """Load laws_de.csv if it exists.

    Schema: citation, text, title
    Prepends title to text for better retrieval context.
    """
    if not LAWS_CSV.exists():
        print(f"  laws_de.csv not found at {LAWS_CSV}, skipping.")
        return pd.DataFrame(columns=["citation", "text", "source"])

    print("Loading laws_de.csv...")
    df = pd.read_csv(LAWS_CSV)
    print(f"  Loaded {len(df):,} rows")
    print(f"  Columns: {df.columns.tolist()}")

    # Prepend title to text for better retrieval (title contains law name)
    if "title" in df.columns:
        df["text"] = df["title"].fillna("") + " — " + df["text"].fillna("")

    df["source"] = "law"
    return df[["citation", "text", "source"]]


@timed
def build_corpus():
    """Build the unified corpus."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load both sources
    court_df = load_court_considerations()
    laws_df = load_laws()

    # Combine
    print("\nCombining sources...")
    corpus = pd.concat(
        [court_df[["citation", "text", "source"]], laws_df],
        ignore_index=True,
    )

    # Drop rows with missing citation or text
    before = len(corpus)
    corpus = corpus.dropna(subset=["citation", "text"])
    corpus = corpus[corpus["text"].str.strip().str.len() > 0]
    print(f"  Dropped {before - len(corpus):,} rows with missing data")

    # Assign unique doc_id
    corpus = corpus.reset_index(drop=True)
    corpus["doc_id"] = corpus.index

    # Extract parent case
    print("Extracting parent cases...")
    corpus["parent_case"] = corpus["citation"].apply(parse_citation_to_parent)

    # Clean text
    print("Cleaning text...")
    corpus["text"] = corpus["text"].apply(clean_legal_text)

    # Stats
    print(f"\nCorpus statistics:")
    print(f"  Total documents: {len(corpus):,}")
    print(f"  Court decisions: {(corpus['source'] == 'court').sum():,}")
    print(f"  Laws: {(corpus['source'] == 'law').sum():,}")
    print(f"  Unique citations: {corpus['citation'].nunique():,}")
    print(f"  Unique parent cases: {corpus['parent_case'].nunique():,}")

    # Save corpus
    print(f"\nSaving corpus to {CORPUS_PARQUET}...")
    corpus.to_parquet(CORPUS_PARQUET, index=False)
    print(f"  Saved ({CORPUS_PARQUET.stat().st_size / 1e9:.2f} GB)")

    # Build and save citation → doc_id mapping
    print(f"Saving citation mapping to {CITATION_TO_ID_JSON}...")
    citation_to_id = {}
    for _, row in corpus.iterrows():
        citation_to_id[row["citation"]] = int(row["doc_id"])
    with open(CITATION_TO_ID_JSON, "w", encoding="utf-8") as f:
        json.dump(citation_to_id, f, ensure_ascii=False)
    print(f"  Saved {len(citation_to_id):,} citation mappings")

    return corpus


def main():
    print("=" * 70)
    print("  Step 02: Build Unified Corpus")
    print("=" * 70)
    corpus = build_corpus()
    print("\nDone!")


if __name__ == "__main__":
    main()
