"""Enhanced graph retrieval with 5 complementary signals.

Signals:
1. Score-weighted PPR: Reset vector weighted by BM25+semantic scores
2. HITS algorithm: Hub/Authority scores on candidate subgraph
3. Bibliographic coupling: Shared outgoing citations between candidates
4. Community retrieval: Leiden community members of seed nodes
5. Sibling expansion: Other Erwägungen from same parent decision
"""

import json
import pickle
from collections import defaultdict

import pandas as pd

try:
    import igraph as ig
except ImportError:
    ig = None


class EnhancedGraphRetriever:
    """Graph-based retrieval with 5 complementary signals."""

    def __init__(self, graph_data: dict, community_data: dict, corpus: pd.DataFrame):
        self.graph = graph_data["graph"]
        self.parent_to_idx = graph_data["parent_to_idx"]
        self.parent_to_docs = graph_data["parent_to_docs"]
        self.community_data = community_data
        self.corpus = corpus

        # Build doc_id → parent mapping
        self.doc_to_parent = {}
        for _, row in corpus.iterrows():
            self.doc_to_parent[int(row["doc_id"])] = row["parent_case"]

        # Build parent → doc_ids for fast sibling lookup (already in graph_data)
        # Also build citation → doc_id for direct lookup
        self.citation_to_doc = {}
        for _, row in corpus.iterrows():
            self.citation_to_doc[row["citation"]] = int(row["doc_id"])

    def score_weighted_ppr(
        self,
        seed_scored: list[tuple[int, float]],
        top_k: int = 50,
        alpha: float = 0.40,
    ) -> list[tuple[int, float]]:
        """PPR with reset vector weighted by retrieval scores (not uniform).

        Args:
            seed_scored: list of (doc_id, score) from BM25/semantic
            alpha: damping factor (lower = more exploration)
        """
        if ig is None:
            return []

        # Convert to parent-level scores (sum scores per parent)
        parent_scores = defaultdict(float)
        for doc_id, score in seed_scored:
            parent = self.doc_to_parent.get(doc_id)
            if parent and parent in self.parent_to_idx:
                parent_scores[parent] += max(score, 0.01)

        if not parent_scores:
            return []

        # Build weighted reset vector
        reset_vector = [0.0] * self.graph.vcount()
        total = sum(parent_scores.values())
        for parent, score in parent_scores.items():
            idx = self.parent_to_idx[parent]
            reset_vector[idx] = score / total

        # Run PPR on undirected view for bidirectional exploration
        ppr_scores = self.graph.personalized_pagerank(
            reset=reset_vector,
            damping=1.0 - alpha,  # igraph uses damping = 1 - restart_prob
            directed=False,
            weights="weight" if "weight" in self.graph.es.attributes() else None,
        )

        # Rank and expand to doc_ids
        scored = [(i, s) for i, s in enumerate(ppr_scores) if s > 0]
        scored.sort(key=lambda x: -x[1])

        seed_parents = set(parent_scores.keys())
        result = []
        for node_idx, score in scored[:top_k * 3]:
            parent = self.graph.vs[node_idx]["name"]
            if parent in seed_parents:
                continue  # Skip seeds (already retrieved)
            doc_ids = self.parent_to_docs.get(parent, [])
            for did in doc_ids:
                result.append((did, score))
            if len(result) >= top_k:
                break

        return result[:top_k]

    def hits_authority(
        self,
        candidate_doc_ids: list[int],
        top_k: int = 30,
    ) -> list[tuple[int, float]]:
        """HITS algorithm: find high-authority nodes in candidate subgraph.

        Builds subgraph from candidates + 1-hop neighbors, runs HITS,
        returns top authorities (landmark cases/articles).
        """
        if ig is None or self.graph.vcount() == 0:
            return []

        # Get parent nodes for candidates
        candidate_parents = set()
        for doc_id in candidate_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if parent and parent in self.parent_to_idx:
                candidate_parents.add(parent)

        if len(candidate_parents) < 2:
            return []

        # Get candidate node indices + 1-hop neighbors
        candidate_indices = set()
        for parent in candidate_parents:
            idx = self.parent_to_idx[parent]
            candidate_indices.add(idx)
            for neighbor in self.graph.neighbors(idx, mode="all"):
                candidate_indices.add(neighbor)

        candidate_indices = list(candidate_indices)
        if len(candidate_indices) < 3:
            return []

        # Build subgraph
        subgraph = self.graph.subgraph(candidate_indices)

        # Run HITS
        try:
            hits = subgraph.authority_score(weights="weight" if "weight" in subgraph.es.attributes() else None)
        except Exception:
            return []

        # Map back to original graph
        scored = []
        for sub_idx, auth_score in enumerate(hits):
            if auth_score > 0:
                orig_idx = candidate_indices[sub_idx]
                parent = self.graph.vs[orig_idx]["name"]
                if parent not in candidate_parents:  # New discoveries
                    scored.append((parent, auth_score))

        scored.sort(key=lambda x: -x[1])

        result = []
        for parent, score in scored[:top_k]:
            doc_ids = self.parent_to_docs.get(parent, [])
            for did in doc_ids:
                result.append((did, score))
            if len(result) >= top_k:
                break

        return result[:top_k]

    def bibliographic_coupling(
        self,
        seed_doc_ids: list[int],
        top_k: int = 30,
    ) -> list[tuple[int, float]]:
        """Find documents that share outgoing citations with seed documents.

        Two documents citing the same things are likely topically related.
        """
        if ig is None:
            return []

        seed_parents = set()
        for doc_id in seed_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if parent and parent in self.parent_to_idx:
                seed_parents.add(parent)

        if not seed_parents:
            return []

        # Collect outgoing neighbors of seeds
        seed_targets = defaultdict(set)  # target → set of seed parents that cite it
        for parent in seed_parents:
            idx = self.parent_to_idx[parent]
            for neighbor in self.graph.neighbors(idx, mode="out"):
                target = self.graph.vs[neighbor]["name"]
                seed_targets[target].add(parent)

        # Find non-seed nodes that also cite these targets
        coupling_scores = defaultdict(float)
        for target, citing_seeds in seed_targets.items():
            if target not in self.parent_to_idx:
                continue
            target_idx = self.parent_to_idx[target]
            # Who else cites this target?
            for in_neighbor in self.graph.neighbors(target_idx, mode="in"):
                neighbor_parent = self.graph.vs[in_neighbor]["name"]
                if neighbor_parent not in seed_parents:
                    # Score = number of shared targets
                    coupling_scores[neighbor_parent] += len(citing_seeds)

        if not coupling_scores:
            return []

        max_score = max(coupling_scores.values())
        result = []
        for parent, score in sorted(coupling_scores.items(), key=lambda x: -x[1])[:top_k]:
            norm_score = score / max_score
            doc_ids = self.parent_to_docs.get(parent, [])
            for did in doc_ids:
                result.append((did, norm_score))
            if len(result) >= top_k:
                break

        return result[:top_k]

    def community_expansion(
        self,
        seed_doc_ids: list[int],
        max_per_community: int = 20,
        level: str = "level_0",
    ) -> list[tuple[int, float]]:
        """Retrieve high-degree community members of seed documents."""
        if level not in self.community_data:
            return []

        assignments = self.community_data[level].get("assignments", {})

        seed_communities = set()
        seed_parents = set()
        for doc_id in seed_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if parent:
                seed_parents.add(parent)
                if parent in assignments:
                    seed_communities.add(assignments[parent])

        if not seed_communities:
            return []

        # Collect community members, sorted by degree (most connected first)
        community_members = defaultdict(list)
        for parent, comm_id in assignments.items():
            if comm_id in seed_communities and parent not in seed_parents:
                # Get degree if available
                if parent in self.parent_to_idx:
                    idx = self.parent_to_idx[parent]
                    degree = self.graph.degree(idx, mode="all")
                else:
                    degree = 0
                community_members[comm_id].append((parent, degree))

        result = []
        for comm_id in seed_communities:
            members = community_members[comm_id]
            # Sort by degree descending — return highest-degree nodes
            members.sort(key=lambda x: -x[1])
            for parent, degree in members[:max_per_community]:
                doc_ids = self.parent_to_docs.get(parent, [])
                score = 1.0 / (1 + len(members))
                for did in doc_ids:
                    result.append((did, score))

        return result

    def sibling_expansion(
        self,
        confirmed_doc_ids: list[int],
        max_siblings_per_parent: int = 20,
    ) -> list[tuple[int, float]]:
        """Expand confirmed citations to sibling considerations from same parent.

        When "BGE 137 IV 122 E. 6.2" is relevant, include other Erwägungen from
        the same parent decision (E. 4.1, E. 6.4, etc.) as candidates.
        """
        seen_parents = set()
        confirmed_set = set(confirmed_doc_ids)
        result = []

        for doc_id in confirmed_doc_ids:
            parent = self.doc_to_parent.get(doc_id)
            if not parent or parent in seen_parents:
                continue
            seen_parents.add(parent)

            siblings = self.parent_to_docs.get(parent, [])
            if len(siblings) <= 1:
                continue

            # Score siblings: closer doc_ids to confirmed ones get slightly higher scores
            for sib_id in siblings[:max_siblings_per_parent]:
                if sib_id not in confirmed_set:
                    # Siblings of confirmed citations get high scores
                    result.append((sib_id, 0.8))

        return result

    def citation_seed_expansion(
        self,
        parent_citations: list[str],
        top_k: int = 5000,
    ) -> list[tuple[int, float]]:
        """Find all documents that cite the given parent citations.

        This is the highest-impact graph signal: when the query mentions
        "Art. 221 StPO", find all court decisions that cite Art. 221 StPO.
        Those decisions are very likely to be gold citations.

        Args:
            parent_citations: list of parent-level citation strings
                (e.g., ["Art. 221 StPO", "BGE 137 IV 122"])
        """
        if ig is None:
            return []

        result = []
        seen_parents = set()

        for parent in parent_citations:
            if parent not in self.parent_to_idx:
                continue

            idx = self.parent_to_idx[parent]

            # Include the direct documents for this citation (highest priority)
            doc_ids = self.parent_to_docs.get(parent, [])
            for did in doc_ids:
                result.append((did, 3.0))

            # Find all nodes that cite this parent (incoming edges)
            citers = self.graph.neighbors(idx, mode="in")

            # Score citers by their degree (more connected = more authoritative)
            citer_scored = []
            for citer_idx in citers:
                citer_parent = self.graph.vs[citer_idx]["name"]
                if citer_parent not in seen_parents:
                    degree = self.graph.degree(citer_idx, mode="all")
                    citer_scored.append((citer_parent, citer_idx, degree))
                    seen_parents.add(citer_parent)

            # Sort by degree descending — higher degree = more important case
            citer_scored.sort(key=lambda x: -x[2])

            for citer_parent, _, degree in citer_scored:
                doc_ids = self.parent_to_docs.get(citer_parent, [])
                score = 1.0 + min(degree / 100.0, 1.0)  # Score 1.0-2.0 based on degree
                for did in doc_ids:
                    result.append((did, score))

            # Also find nodes cited BY this parent (outgoing edges)
            cited = self.graph.neighbors(idx, mode="out")
            for cited_idx in cited:
                cited_parent = self.graph.vs[cited_idx]["name"]
                if cited_parent not in seen_parents:
                    seen_parents.add(cited_parent)
                    doc_ids = self.parent_to_docs.get(cited_parent, [])
                    for did in doc_ids:
                        result.append((did, 0.5))

        return result[:top_k]

    def get_all_signals(
        self,
        seed_scored: list[tuple[int, float]],
        candidate_doc_ids: list[int],
        confirmed_doc_ids: list[int],
        query_parent_citations: list[str] = None,
        ppr_alpha: float = 0.40,
        ppr_top_k: int = 50,
        hits_top_k: int = 30,
        coupling_top_k: int = 30,
        community_max: int = 20,
        sibling_max: int = 20,
    ) -> dict[str, list[tuple[int, float]]]:
        """Run all graph signals and return them as a dict.

        Args:
            seed_scored: (doc_id, retrieval_score) from BM25/semantic
            candidate_doc_ids: all candidate doc_ids for HITS subgraph
            confirmed_doc_ids: high-confidence doc_ids for sibling expansion
            query_parent_citations: parent citations explicitly mentioned in query
        """
        seed_ids = [d for d, _ in seed_scored[:40]]

        signals = {
            "ppr": self.score_weighted_ppr(seed_scored, top_k=ppr_top_k, alpha=ppr_alpha),
            "hits": self.hits_authority(candidate_doc_ids, top_k=hits_top_k),
            "coupling": self.bibliographic_coupling(seed_ids, top_k=coupling_top_k),
            "community": self.community_expansion(seed_ids, max_per_community=community_max),
            "siblings": self.sibling_expansion(confirmed_doc_ids, max_siblings_per_parent=sibling_max),
        }

        # Citation seed expansion (highest impact signal)
        if query_parent_citations:
            signals["citation_seeds"] = self.citation_seed_expansion(
                query_parent_citations, top_k=200
            )

        return signals
