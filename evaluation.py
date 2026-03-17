"""Evaluation metrics matching the Kaggle competition (Macro F1 at citation level)."""

import pandas as pd
from utils import parse_ground_truth_citations


def compute_f1(predicted: set[str], ground_truth: set[str]) -> float:
    """Compute citation-level F1 for a single query.

    Args:
        predicted: Set of predicted citation strings.
        ground_truth: Set of ground-truth citation strings.

    Returns:
        F1 score (0.0 to 1.0). Returns 0.0 if both sets are empty or
        if there's no overlap.
    """
    if not predicted and not ground_truth:
        return 1.0
    if not predicted or not ground_truth:
        return 0.0

    tp = len(predicted & ground_truth)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(ground_truth) if ground_truth else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_macro_f1(
    predictions: dict[str, set[str]],
    ground_truths: dict[str, set[str]],
) -> float:
    """Compute Macro F1 across all queries.

    Args:
        predictions: Dict mapping question_id → set of predicted citations.
        ground_truths: Dict mapping question_id → set of ground-truth citations.

    Returns:
        Macro F1 score (average of per-query F1).
    """
    f1_scores = []
    for qid in ground_truths:
        pred = predictions.get(qid, set())
        gt = ground_truths[qid]
        f1_scores.append(compute_f1(pred, gt))

    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def load_ground_truth(csv_path: str) -> dict[str, set[str]]:
    """Load ground-truth citations from train.csv or val.csv.

    Expected columns: question_id (or id), question, citations (or relevant_citations).
    Returns dict mapping question_id → set of citation strings.
    """
    df = pd.read_csv(csv_path)

    # Detect column names (competition format may vary)
    id_col = None
    for candidate in ["query_id", "question_id", "id", "qid"]:
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        df["query_id"] = df.index.astype(str)
        id_col = "query_id"

    cite_col = None
    for candidate in ["gold_citations", "citations", "relevant_citations", "citation", "answer"]:
        if candidate in df.columns:
            cite_col = candidate
            break
    if cite_col is None:
        raise ValueError(
            f"Cannot find citation column in {csv_path}. "
            f"Available columns: {df.columns.tolist()}"
        )

    gt = {}
    for _, row in df.iterrows():
        qid = str(row[id_col])
        citations = parse_ground_truth_citations(row[cite_col])
        gt[qid] = set(citations)

    return gt


def parse_submission(csv_path: str) -> dict[str, set[str]]:
    """Parse a submission CSV file.

    Expected columns: question_id, citations.
    """
    df = pd.read_csv(csv_path)

    id_col = None
    for candidate in ["query_id", "question_id", "id", "qid"]:
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        df["query_id"] = df.index.astype(str)
        id_col = "query_id"

    cite_col = None
    for candidate in ["predicted_citations", "citations", "prediction", "gold_citations", "answer"]:
        if candidate in df.columns:
            cite_col = candidate
            break
    if cite_col is None:
        raise ValueError(
            f"Cannot find citation column in {csv_path}. "
            f"Available columns: {df.columns.tolist()}"
        )

    preds = {}
    for _, row in df.iterrows():
        qid = str(row[id_col])
        citations = parse_ground_truth_citations(row[cite_col])
        preds[qid] = set(citations)

    return preds


def evaluate_submission(submission_path: str, ground_truth_path: str) -> float:
    """Evaluate a submission file against ground truth.

    Args:
        submission_path: Path to submission CSV.
        ground_truth_path: Path to ground-truth CSV (train.csv or val.csv).

    Returns:
        Macro F1 score.
    """
    preds = parse_submission(submission_path)
    gt = load_ground_truth(ground_truth_path)
    return compute_macro_f1(preds, gt)


def evaluate_predictions(
    predictions: dict[str, set[str]],
    ground_truth_path: str,
    verbose: bool = True,
) -> float:
    """Evaluate in-memory predictions against ground truth file.

    Args:
        predictions: Dict mapping question_id → set of predicted citations.
        ground_truth_path: Path to ground-truth CSV.
        verbose: If True, print per-query breakdown.

    Returns:
        Macro F1 score.
    """
    gt = load_ground_truth(ground_truth_path)
    f1_scores = {}

    for qid in sorted(gt.keys()):
        pred = predictions.get(qid, set())
        f1 = compute_f1(pred, gt[qid])
        f1_scores[qid] = f1

        if verbose:
            print(
                f"  Q{qid}: F1={f1:.3f} "
                f"(pred={len(pred)}, gt={len(gt[qid])}, "
                f"tp={len(pred & gt[qid])})"
            )

    macro_f1 = sum(f1_scores.values()) / len(f1_scores) if f1_scores else 0.0
    if verbose:
        print(f"\n  Macro F1: {macro_f1:.4f}")
    return macro_f1
