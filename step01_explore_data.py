"""Step 01: Exploratory Data Analysis on all competition files.

Run: python step01_explore_data.py
"""

import sys
from pathlib import Path

import pandas as pd

from config import (
    PROJECT_DIR, TRAIN_CSV, VAL_CSV, TEST_CSV,
    LAWS_CSV, COURT_CSV, SAMPLE_SUBMISSION_CSV,
)
from utils import (
    parse_citation_to_parent, parse_ground_truth_citations,
    extract_cross_references, BGE_PATTERN, DOCKET_PATTERN, ARTICLE_PATTERN,
)


def explore_csv(path: Path, name: str, nrows: int | None = None):
    """Print schema and sample rows for a CSV file."""
    print(f"\n{'='*70}")
    print(f"  {name}: {path.name}")
    print(f"{'='*70}")

    if not path.exists():
        print(f"  *** FILE NOT FOUND: {path} ***")
        print(f"  Download from Kaggle and place in {PROJECT_DIR}")
        return None

    df = pd.read_csv(path, nrows=nrows)
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  Dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  Null counts:\n{df.isnull().sum().to_string()}")
    print(f"\n  Sample rows:")
    for i, row in df.head(3).iterrows():
        print(f"  --- Row {i} ---")
        for col in df.columns:
            val = str(row[col])
            if len(val) > 200:
                val = val[:200] + "..."
            print(f"    {col}: {val}")
    return df


def analyze_citations(df: pd.DataFrame, cite_col: str, label: str):
    """Analyze citation patterns in ground-truth data."""
    print(f"\n{'='*70}")
    print(f"  Citation Analysis: {label}")
    print(f"{'='*70}")

    all_citations = []
    citation_counts = []
    for _, row in df.iterrows():
        cites = parse_ground_truth_citations(row[cite_col])
        all_citations.extend(cites)
        citation_counts.append(len(cites))

    print(f"  Total queries: {len(df)}")
    print(f"  Total citations: {len(all_citations)}")
    print(f"  Unique citations: {len(set(all_citations))}")
    print(f"  Citations per query:")
    print(f"    Min: {min(citation_counts)}")
    print(f"    Max: {max(citation_counts)}")
    print(f"    Mean: {sum(citation_counts)/len(citation_counts):.1f}")
    print(f"    Median: {sorted(citation_counts)[len(citation_counts)//2]}")

    # Citation type breakdown
    bge_count = sum(1 for c in all_citations if BGE_PATTERN.search(c))
    docket_count = sum(1 for c in all_citations if DOCKET_PATTERN.search(c))
    article_count = sum(1 for c in all_citations if ARTICLE_PATTERN.search(c))
    other_count = len(all_citations) - bge_count - docket_count - article_count

    print(f"\n  Citation types:")
    print(f"    BGE:     {bge_count} ({100*bge_count/len(all_citations):.1f}%)")
    print(f"    Docket:  {docket_count} ({100*docket_count/len(all_citations):.1f}%)")
    print(f"    Article: {article_count} ({100*article_count/len(all_citations):.1f}%)")
    print(f"    Other:   {other_count} ({100*other_count/len(all_citations):.1f}%)")

    # Sample citations
    print(f"\n  Sample citations (first 10):")
    for c in all_citations[:10]:
        parent = parse_citation_to_parent(c)
        print(f"    '{c}' → parent: '{parent}'")

    return set(all_citations)


def check_coverage(gold_citations: set[str], corpus_citations: set[str]):
    """Check what fraction of gold citations exist in corpus."""
    print(f"\n{'='*70}")
    print(f"  Coverage Analysis")
    print(f"{'='*70}")

    # Exact match
    exact_match = gold_citations & corpus_citations
    print(f"  Gold citations: {len(gold_citations)}")
    print(f"  Corpus citations: {len(corpus_citations)}")
    print(f"  Exact match: {len(exact_match)} ({100*len(exact_match)/len(gold_citations):.1f}%)")

    # Parent-level match
    gold_parents = {parse_citation_to_parent(c) for c in gold_citations}
    corpus_parents = {parse_citation_to_parent(c) for c in corpus_citations}
    parent_match = gold_parents & corpus_parents
    print(f"  Gold parents: {len(gold_parents)}")
    print(f"  Corpus parents: {len(corpus_parents)}")
    print(f"  Parent match: {len(parent_match)} ({100*len(parent_match)/len(gold_parents):.1f}%)")

    # Show unmatched
    unmatched = gold_citations - exact_match
    if unmatched:
        print(f"\n  Unmatched gold citations (first 10):")
        for c in sorted(unmatched)[:10]:
            print(f"    '{c}'")


def analyze_court_considerations(nrows: int = 100_000):
    """Analyze citation and text patterns in court_considerations.csv."""
    print(f"\n{'='*70}")
    print(f"  Court Considerations Analysis (first {nrows} rows)")
    print(f"{'='*70}")

    if not COURT_CSV.exists():
        print("  *** court_considerations.csv not found ***")
        return set()

    df = pd.read_csv(COURT_CSV, nrows=nrows)
    citations = set(df["citation"].dropna().unique())

    # Text length stats
    text_lengths = df["text"].str.len()
    print(f"  Text length: min={text_lengths.min()}, max={text_lengths.max()}, "
          f"mean={text_lengths.mean():.0f}, median={text_lengths.median():.0f}")

    # Citation type breakdown
    bge_count = sum(1 for c in citations if BGE_PATTERN.search(c))
    docket_count = sum(1 for c in citations if DOCKET_PATTERN.search(c))
    print(f"  Citation types in corpus (sample):")
    print(f"    BGE: {bge_count}")
    print(f"    Docket: {docket_count}")
    print(f"    Total unique: {len(citations)}")

    # Cross-reference density
    ref_counts = []
    for text in df["text"].head(1000):
        refs = extract_cross_references(text)
        ref_counts.append(len(refs))
    avg_refs = sum(ref_counts) / len(ref_counts)
    print(f"  Cross-refs per doc (sample of 1000): mean={avg_refs:.1f}")

    # Sample
    print(f"\n  Sample citations:")
    for c in sorted(citations)[:5]:
        print(f"    '{c}'")

    return citations


def main():
    print("=" * 70)
    print("  Step 01: Exploratory Data Analysis")
    print("=" * 70)

    # Explore each CSV
    train_df = explore_csv(TRAIN_CSV, "Training Data")
    val_df = explore_csv(VAL_CSV, "Validation Data")
    explore_csv(TEST_CSV, "Test Data")
    explore_csv(LAWS_CSV, "Laws (German)", nrows=100)
    explore_csv(COURT_CSV, "Court Considerations", nrows=5)
    explore_csv(SAMPLE_SUBMISSION_CSV, "Sample Submission")

    # Analyze citations if train/val data exists
    gold_citations = set()
    cite_col_candidates = ["gold_citations", "citations", "relevant_citations", "citation", "answer"]

    if train_df is not None:
        for col in cite_col_candidates:
            if col in train_df.columns:
                gold = analyze_citations(train_df, col, "Training")
                gold_citations |= gold
                break

    if val_df is not None:
        for col in cite_col_candidates:
            if col in val_df.columns:
                gold = analyze_citations(val_df, col, "Validation")
                gold_citations |= gold
                break

    # Court considerations analysis
    corpus_citations = analyze_court_considerations()

    # Coverage check
    if gold_citations and corpus_citations:
        check_coverage(gold_citations, corpus_citations)

    print(f"\n{'='*70}")
    print("  EDA Complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
