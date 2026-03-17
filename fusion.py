"""Weighted Reciprocal Rank Fusion for combining multiple retrieval signals.

Each signal can have a different weight reflecting its reliability:
- Direct citation lookup: highest weight (exact matches)
- BM25 with translated queries: high weight
- Semantic search: medium weight
- Graph signals: lower weights (exploratory)
"""

from collections import defaultdict


# Default signal weights (can be overridden)
DEFAULT_WEIGHTS = {
    "direct_citation": 3.0,
    "bm25_de": 2.0,
    "bm25_mt_de": 1.5,
    "bm25_variant_0": 1.2,
    "bm25_variant_1": 1.0,
    "bm25_variant_2": 0.8,
    "bm25_concepts": 1.0,
    "bm25_en_fallback": 0.8,
    "bm25_hyde": 1.0,
    "semantic_en": 1.2,
    "semantic_de": 1.2,
    "semantic_hyde": 0.8,
    "ppr": 0.8,
    "hits": 0.5,
    "coupling": 0.6,
    "community": 0.3,
    "siblings": 1.5,
    "citation_seeds": 4.0,
    "cross_signal_boost": 5.0,
}


def weighted_rrf(
    signal_lists: dict[str, list[tuple[int, float]]],
    k: int = 60,
    weights: dict[str, float] = None,
) -> list[tuple[int, float]]:
    """Weighted Reciprocal Rank Fusion.

    Args:
        signal_lists: dict mapping signal_name → ranked list of (doc_id, score)
        k: RRF constant (higher = more equal weighting across ranks)
        weights: dict mapping signal_name → weight multiplier

    Returns:
        Fused ranked list of (doc_id, weighted_rrf_score)
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    scores = defaultdict(float)
    for signal_name, result_list in signal_lists.items():
        w = weights.get(signal_name, 1.0)
        if w == 0 or not result_list:
            continue
        for rank, (doc_id, _score) in enumerate(result_list):
            scores[doc_id] += w / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: -x[1])


def simple_rrf(
    result_lists: list[list[tuple[int, float]]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Standard (unweighted) RRF for backward compatibility.

    Args:
        result_lists: List of ranked lists, each containing (doc_id, score)
        k: RRF constant

    Returns:
        Fused ranked list of (doc_id, rrf_score)
    """
    scores = defaultdict(float)
    for result_list in result_lists:
        for rank, (doc_id, _score) in enumerate(result_list):
            scores[doc_id] += 1.0 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: -x[1])


def cross_signal_boost(
    signal_lists: dict[str, list[tuple[int, float]]],
    content_signals: list[str],
    graph_signals: list[str],
    boost_factor: float = 3.0,
) -> dict[str, list[tuple[int, float]]]:
    """Boost documents that appear in both content AND graph signals.

    Documents found by both BM25/semantic AND citation graph are much more
    likely to be relevant than those found by either alone.
    """
    # Collect doc_ids from content signals
    content_docs = set()
    for sig in content_signals:
        if sig in signal_lists:
            for doc_id, _ in signal_lists[sig]:
                content_docs.add(doc_id)

    # Collect doc_ids from graph signals
    graph_docs = set()
    for sig in graph_signals:
        if sig in signal_lists:
            for doc_id, _ in signal_lists[sig]:
                graph_docs.add(doc_id)

    # Find intersection
    intersection = content_docs & graph_docs
    if not intersection:
        return signal_lists

    # Create a boosted signal for the intersection
    boosted = []
    for doc_id in intersection:
        boosted.append((doc_id, boost_factor))

    result = dict(signal_lists)
    result["cross_signal_boost"] = boosted
    return result


def find_score_elbow(scores: list[float], min_count: int = 10, max_count: int = 50) -> int:
    """Find the natural elbow/gap in a descending score distribution.

    Looks for the largest relative drop in scores within the [min_count, max_count] range.

    Args:
        scores: Descending list of scores
        min_count: Minimum number of results
        max_count: Maximum number of results

    Returns:
        Optimal count (index where the biggest gap occurs)
    """
    if len(scores) <= min_count:
        return len(scores)

    max_idx = min(max_count, len(scores) - 1)

    best_gap = 0.0
    best_idx = min_count

    for i in range(min_count, max_idx):
        if scores[i] > 0:
            relative_gap = (scores[i] - scores[i + 1]) / scores[i]
            if relative_gap > best_gap:
                best_gap = relative_gap
                best_idx = i + 1

    # Only use elbow if the gap is significant (>15% relative drop)
    if best_gap > 0.15:
        return best_idx

    # Fallback: return midpoint
    return min(max_count, len(scores))


def adaptive_citation_count(
    claude_estimate: int,
    score_elbow: int,
    val_calibrated_threshold: int = 25,
) -> int:
    """Combine three signals for optimal citation count.

    Args:
        claude_estimate: Claude's prediction of citation count
        score_elbow: Score-gap-based elbow detection
        val_calibrated_threshold: Static threshold from val optimization

    Returns:
        Final citation count
    """
    # Weighted average with bounds
    count = int(0.4 * claude_estimate + 0.3 * score_elbow + 0.3 * val_calibrated_threshold)
    return max(8, min(50, count))
