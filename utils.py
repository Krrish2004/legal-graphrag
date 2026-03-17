"""Utility functions for the Hybrid GraphRAG Legal Retrieval pipeline."""

import gc
import json
import re
import time
import functools
from typing import Optional

import torch


# ── GPU Cleanup ────────────────────────────────────────────────────────────

def clear_gpu():
    """Free GPU memory by clearing caches and running garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_device() -> torch.device:
    """Return CUDA device. Raises RuntimeError if no GPU available."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required but not available. "
            "If nvidia-smi shows the GPU is fine, reboot to clear CUDA error state. "
            "Do NOT fall back to CPU — embedding 2.6M docs on CPU would take days."
        )
    return torch.device("cuda")


# ── Timing ─────────────────────────────────────────────────────────────────

def timed(func):
    """Decorator that prints execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        if elapsed < 60:
            print(f"[{func.__name__}] {elapsed:.1f}s")
        elif elapsed < 3600:
            print(f"[{func.__name__}] {elapsed/60:.1f}min")
        else:
            print(f"[{func.__name__}] {elapsed/3600:.1f}h")
        return result
    return wrapper


# ── Citation Parsing ───────────────────────────────────────────────────────

# Patterns for different Swiss legal citation types
BGE_PATTERN = re.compile(
    r'BGE\s+(\d+)\s+([IVX]+)\s+(\d+)'
)
DOCKET_PATTERN = re.compile(
    r'(\d[A-Z])[_.](\d+)/(\d{4})'
)
ARTICLE_PATTERN = re.compile(
    r'Art\.\s*(\d+[a-z]?)\s+(?:(?:Abs|lit|Ziff|Bst|al|cpv)\.\s*\S+\s+)*([A-Z][A-Za-z]{1,})'
)
# Broader pattern to catch consideration-level citations like "BGE 139 I 2 E. 1.12.2011"
BGE_FULL_PATTERN = re.compile(
    r'BGE\s+\d+\s+[IVX]+\s+\d+(?:\s+[ES]\.\s*[\d.]+)?'
)


def parse_citation_to_parent(citation: str) -> str:
    """Extract parent case/law reference from a full citation string.

    Groups citations by their parent:
    - BGE considerations → parent decision: 'BGE 139 I 2 E. 3.1' → 'BGE 139 I 2'
    - Docket considerations → parent docket: '1C_100/2020 E. 3.1' → '1C_100/2020'
    - Article paragraphs → parent article+law: 'Art. 8 Abs. 2 BV' → 'Art. 8 BV'
    """
    # Try BGE pattern first
    m = BGE_PATTERN.search(citation)
    if m:
        return f"BGE {m.group(1)} {m.group(2)} {m.group(3)}"

    # Try docket pattern
    m = DOCKET_PATTERN.search(citation)
    if m:
        return f"{m.group(1)}_{m.group(2)}/{m.group(3)}"

    # Try article pattern — groups by Art. N LawCode (strips Abs/lit/Ziff)
    m = ARTICLE_PATTERN.search(citation)
    if m:
        return f"Art. {m.group(1)} {m.group(2)}"

    # Fallback: return as-is (strip trailing consideration markers)
    cleaned = re.sub(r'\s+[ES]\.\s*[\d.]+.*$', '', citation).strip()
    return cleaned if cleaned else citation


def extract_cross_references(text: str) -> list[str]:
    """Extract all cross-references from a legal text.

    Returns list of parent-level citation strings found in the text.
    """
    refs = set()

    # BGE references
    for m in BGE_PATTERN.finditer(text):
        refs.add(f"BGE {m.group(1)} {m.group(2)} {m.group(3)}")

    # Docket references
    for m in DOCKET_PATTERN.finditer(text):
        refs.add(f"{m.group(1)}_{m.group(2)}/{m.group(3)}")

    # Article references
    for m in ARTICLE_PATTERN.finditer(text):
        refs.add(f"Art. {m.group(1)} {m.group(2)}")

    return sorted(refs)


def parse_ground_truth_citations(citation_string: str) -> list[str]:
    """Parse ground-truth citation string from competition data.

    The competition format separates citations with '; '.
    Returns a list of individual citation strings.
    """
    if not citation_string or (isinstance(citation_string, float)):
        return []
    return [c.strip() for c in str(citation_string).split(";") if c.strip()]


def format_citations_for_submission(citations: list[str]) -> str:
    """Format a list of citations into the competition submission format.

    Joins citations with '; ' separator.
    """
    return ";".join(sorted(set(citations)))


# ── Data Loading Helpers ───────────────────────────────────────────────────

def load_json(path) -> dict:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    """Save data to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ── Text Processing ───────────────────────────────────────────────────────

def truncate_text(text: str, max_chars: int = 1000) -> str:
    """Truncate text to max_chars, cutting at word boundary."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars * 0.8:
        return truncated[:last_space] + "..."
    return truncated + "..."


def clean_legal_text(text: str) -> str:
    """Basic cleaning for legal text."""
    if not isinstance(text, str):
        return ""
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text
