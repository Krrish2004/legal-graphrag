"""Step 09: Hierarchical Leiden community detection on citation graph.

Runs Leiden at 3 resolutions (fine→coarse) and saves community assignments.

Produces: artifacts/community_assignments.json

Run: python step09_community_detection.py
"""

import json
import pickle
import sys

from config import (
    CITATION_GRAPH_PICKLE, COMMUNITY_ASSIGNMENTS_JSON,
    LEIDEN_RESOLUTIONS, ARTIFACTS_DIR,
)
from utils import timed

try:
    import igraph as ig
    import leidenalg
except ImportError:
    print("Missing packages. Install:")
    print("  pip install igraph leidenalg")
    sys.exit(1)


@timed
def run_community_detection():
    """Run hierarchical Leiden community detection."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load graph
    print("Loading citation graph...")
    with open(CITATION_GRAPH_PICKLE, "rb") as f:
        data = pickle.load(f)
    g = data["graph"]
    parent_to_idx = data["parent_to_idx"]
    print(f"  {g.vcount():,} nodes, {g.ecount():,} edges")

    # Convert to undirected for community detection
    print("Converting to undirected graph...")
    g_undirected = g.as_undirected(combine_edges="sum")

    # Run Leiden at multiple resolutions
    community_assignments = {}

    for level, resolution in enumerate(LEIDEN_RESOLUTIONS):
        print(f"\nRunning Leiden at resolution={resolution} (level {level})...")
        partition = leidenalg.find_partition(
            g_undirected,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=resolution,
            weights="weight" if "weight" in g_undirected.es.attributes() else None,
            seed=42,
        )

        n_communities = len(partition)
        modularity = partition.modularity
        print(f"  Communities: {n_communities}")
        print(f"  Modularity: {modularity:.4f}")

        # Size distribution
        sizes = [len(c) for c in partition]
        sizes.sort(reverse=True)
        print(f"  Largest: {sizes[0]:,}, Smallest: {sizes[-1]}")
        print(f"  Top 5: {sizes[:5]}")
        print(f"  Singletons: {sum(1 for s in sizes if s == 1)}")

        # Store assignments
        level_key = f"level_{level}"
        assignments = {}
        for node_idx in range(g.vcount()):
            citation = g.vs[node_idx]["name"]
            comm_id = partition.membership[node_idx]
            assignments[citation] = comm_id

        community_assignments[level_key] = {
            "resolution": resolution,
            "n_communities": n_communities,
            "modularity": modularity,
            "assignments": assignments,
        }

    # Save
    print(f"\nSaving to {COMMUNITY_ASSIGNMENTS_JSON}...")
    with open(COMMUNITY_ASSIGNMENTS_JSON, "w", encoding="utf-8") as f:
        json.dump(community_assignments, f, ensure_ascii=False)

    size_mb = COMMUNITY_ASSIGNMENTS_JSON.stat().st_size / 1e6
    print(f"  Saved ({size_mb:.0f} MB)")


def main():
    print("=" * 70)
    print("  Step 09: Leiden Community Detection")
    print("=" * 70)
    run_community_detection()


if __name__ == "__main__":
    main()
