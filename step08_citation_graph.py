"""Step 08: Parse cross-references and build citation graph.

Parses all 2.47M texts for cross-references (BGE, docket, article patterns),
builds an igraph graph with citations as nodes and references as edges.

Produces: artifacts/citation_graph.pickle

Run: python step08_citation_graph.py
"""

import pickle
import sys
from collections import defaultdict

import pandas as pd

from config import (
    CORPUS_PARQUET, CITATION_TO_ID_JSON, CITATION_GRAPH_PICKLE, ARTIFACTS_DIR,
)
from utils import (
    timed, extract_cross_references, parse_citation_to_parent,
    load_json,
)

try:
    import igraph as ig
except ImportError:
    print("Missing igraph. Install: pip install igraph")
    sys.exit(1)


@timed
def build_citation_graph():
    """Build citation graph from corpus cross-references."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load corpus
    print("Loading corpus...")
    corpus = pd.read_parquet(CORPUS_PARQUET)
    print(f"  {len(corpus):,} documents")

    # Build parent → doc_ids mapping
    print("Building parent case mapping...")
    parent_to_docs = defaultdict(list)
    for _, row in corpus.iterrows():
        parent = row["parent_case"]
        parent_to_docs[parent].append(int(row["doc_id"]))

    # Collect unique parent citations as graph nodes
    all_parents = sorted(parent_to_docs.keys())
    parent_to_idx = {p: i for i, p in enumerate(all_parents)}
    n_nodes = len(all_parents)
    print(f"  {n_nodes:,} unique parent citations (graph nodes)")

    # Parse cross-references and build edges
    print("Parsing cross-references...")
    edges = set()
    edge_weights = defaultdict(int)

    batch_size = 100_000
    for batch_start in range(0, len(corpus), batch_size):
        batch = corpus.iloc[batch_start:batch_start + batch_size]
        for _, row in batch.iterrows():
            src_parent = row["parent_case"]
            if src_parent not in parent_to_idx:
                continue
            src_idx = parent_to_idx[src_parent]

            # Extract cross-references from text
            refs = extract_cross_references(row["text"])
            for ref in refs:
                if ref != src_parent and ref in parent_to_idx:
                    tgt_idx = parent_to_idx[ref]
                    edge = (src_idx, tgt_idx)
                    if edge not in edges:
                        edges.add(edge)
                    edge_weights[edge] += 1

        done = min(batch_start + batch_size, len(corpus))
        print(f"  Processed {done:,}/{len(corpus):,} ({100*done/len(corpus):.1f}%)")

    print(f"  {len(edges):,} unique edges")

    # Add intra-case edges (different considerations of same parent case)
    print("Adding intra-case edges...")
    intra_edges = 0
    for parent, doc_ids in parent_to_docs.items():
        if len(doc_ids) > 1 and parent in parent_to_idx:
            # All considerations of the same case are connected
            # (We only track parent-level edges in the graph)
            pass  # Parent-level graph; intra-case = same node
    # Note: intra-case links are implicit since we use parent-level nodes

    # Build igraph
    print("Building igraph...")
    g = ig.Graph(directed=True)
    g.add_vertices(n_nodes)
    g.vs["name"] = all_parents
    g.vs["citation"] = all_parents

    # Add doc count per parent
    g.vs["doc_count"] = [len(parent_to_docs.get(p, [])) for p in all_parents]

    # Add edges
    edge_list = list(edges)
    g.add_edges(edge_list)
    g.es["weight"] = [edge_weights[e] for e in edge_list]

    print(f"\nGraph statistics:")
    print(f"  Nodes: {g.vcount():,}")
    print(f"  Edges: {g.ecount():,}")
    print(f"  Density: {g.density():.6f}")
    components = g.connected_components(mode="weak")
    print(f"  Connected components (weak): {len(components)}")
    largest = max(len(c) for c in components)
    print(f"  Largest component: {largest:,} nodes ({100*largest/g.vcount():.1f}%)")

    # Degree distribution
    degrees = g.degree(mode="all")
    print(f"  Degree: min={min(degrees)}, max={max(degrees)}, "
          f"mean={sum(degrees)/len(degrees):.1f}")

    # Save graph
    print(f"\nSaving graph to {CITATION_GRAPH_PICKLE}...")
    with open(CITATION_GRAPH_PICKLE, "wb") as f:
        pickle.dump({
            "graph": g,
            "parent_to_idx": parent_to_idx,
            "parent_to_docs": dict(parent_to_docs),
        }, f)

    size_mb = CITATION_GRAPH_PICKLE.stat().st_size / 1e6
    print(f"  Saved ({size_mb:.0f} MB)")

    return g


def main():
    print("=" * 70)
    print("  Step 08: Build Citation Graph")
    print("=" * 70)
    build_citation_graph()


if __name__ == "__main__":
    main()
