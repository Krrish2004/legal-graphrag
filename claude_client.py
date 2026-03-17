"""Claude Sonnet agentic reasoning via CLI subprocess.

Uses the `claude` CLI with existing OAuth authentication — no API key needed.
All calls use structured JSON output for reliable parsing.

Functions:
    - query_analysis: Translate, extract concepts, predict citation types
    - generate_hyde: Generate hypothetical German legal text (NO citation strings)
    - batch_verify: Score candidate citations on 0-10 scale
    - expansion_decision: Identify gaps and suggest additional searches
    - estimate_citation_count: Predict optimal threshold
"""

import json
import subprocess
import re
import time
from typing import Optional


def call_claude(prompt: str, timeout: int = 90, retries: int = 1) -> str:
    """Call Claude Sonnet via CLI subprocess.

    Returns the raw text response. Falls back gracefully on failure.
    """
    for attempt in range(retries + 1):
        try:
            result = subprocess.run(
                ["claude", "-p", prompt, "--model", "sonnet", "--output-format", "json"],
                capture_output=True, text=True, timeout=timeout
            )
            if result.returncode == 0 and result.stdout.strip():
                try:
                    data = json.loads(result.stdout)
                    # claude --output-format json returns {"result": "...", ...}
                    if isinstance(data, dict) and "result" in data:
                        return data["result"]
                    return result.stdout.strip()
                except json.JSONDecodeError:
                    return result.stdout.strip()
            if attempt < retries:
                time.sleep(2)
        except subprocess.TimeoutExpired:
            if attempt < retries:
                time.sleep(2)
        except FileNotFoundError:
            return ""
    return ""


def _extract_json(text: str) -> Optional[dict]:
    """Extract JSON object from Claude response text."""
    # Try to find JSON block
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    # Try raw JSON
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    return None


class ClaudeLegalAgent:
    """Wraps all Claude Sonnet calls for Swiss legal citation retrieval."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._available = None

    def is_available(self) -> bool:
        """Check if claude CLI is available."""
        if self._available is not None:
            return self._available
        try:
            result = subprocess.run(
                ["claude", "--version"],
                capture_output=True, text=True, timeout=10
            )
            self._available = result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._available = False
        return self._available

    def query_analysis(self, query_en: str) -> dict:
        """Analyze a legal query: translate, extract concepts, predict citation types.

        Returns dict with keys:
            - translation_de: German translation
            - legal_area: area of law
            - key_concepts: list of legal concepts
            - search_queries_de: list of German search query variants
            - expected_types: dict with article/bge/docket proportions
            - estimated_count: expected number of citations (int)
        """
        if not self.enabled or not self.is_available():
            return self._default_analysis()

        prompt = f"""You are a Swiss law expert. Analyze this English legal question for a Swiss legal citation retrieval task.

Question: {query_en}

Return a JSON object with these fields:
- "translation_de": accurate German translation preserving all legal terms
- "legal_area": primary area of Swiss law (e.g. "Strafprozessrecht", "Sozialversicherungsrecht")
- "key_concepts": list of 3-8 key legal concepts in German
- "relevant_provisions": list of 5-15 specific Swiss legal provisions that are likely relevant, using GERMAN abbreviations. Examples: "Art. 221 StPO", "Art. 41 OR", "Art. 8 BV", "Art. 28 ZGB", "Art. 17 IVG". Include both directly mentioned and implied provisions. Use German codes: ZGB (not CC), OR (not CO), StGB (not CP), StPO (not CPP), BV (not Cst), BGG (not LTF), ATSG (not LPGA), IVG (not LAI), AIG (not LEtr).
- "relevant_bge": list of 0-5 likely relevant BGE decisions by topic. Examples: "BGE 137 IV 122", "BGE 143 IV 168". Only include if you are confident.
- "search_queries_de": list of 3-5 German search query variants (different phrasings/aspects)
- "expected_types": {{"articles": 0.6, "bge": 0.3, "docket": 0.1}} approximate proportions
- "estimated_count": estimated number of citations needed (integer, typically 15-40)

Return ONLY valid JSON, no other text."""

        response = call_claude(prompt, timeout=60)
        if not response:
            return self._default_analysis()

        parsed = _extract_json(response)
        if parsed:
            return {
                "translation_de": parsed.get("translation_de", ""),
                "legal_area": parsed.get("legal_area", ""),
                "key_concepts": parsed.get("key_concepts", []),
                "relevant_provisions": parsed.get("relevant_provisions", []),
                "relevant_bge": parsed.get("relevant_bge", []),
                "search_queries_de": parsed.get("search_queries_de", []),
                "expected_types": parsed.get("expected_types", {"articles": 0.6, "bge": 0.3, "docket": 0.1}),
                "estimated_count": int(parsed.get("estimated_count", 25)),
            }
        return self._default_analysis()

    def _default_analysis(self) -> dict:
        return {
            "translation_de": "",
            "legal_area": "",
            "key_concepts": [],
            "search_queries_de": [],
            "expected_types": {"articles": 0.6, "bge": 0.3, "docket": 0.1},
            "estimated_count": 25,
        }

    def generate_hyde(self, query_en: str, legal_area: str = "") -> str:
        """Generate a hypothetical German legal analysis paragraph (NO citation strings).

        This is for semantic similarity search — the text should discuss the legal
        concepts and reasoning without fabricating specific citation strings.
        """
        if not self.enabled or not self.is_available():
            return ""

        area_hint = f" in the area of {legal_area}" if legal_area else ""
        prompt = f"""You are a Swiss law expert writing in German. Write a 150-200 word paragraph analyzing the legal issues in this question{area_hint}.

Question: {query_en}

IMPORTANT: Do NOT include any specific citation strings (no "Art. X", no "BGE X", no docket numbers).
Instead, describe the legal principles, relevant statutory frameworks, and judicial reasoning that would apply.
Write in German legal academic style.

Output the paragraph only, no other text."""

        return call_claude(prompt, timeout=45)

    def batch_verify(self, query_en: str, candidates: list[tuple[str, str]]) -> list[dict]:
        """Score candidate citations for relevance.

        Args:
            query_en: English query
            candidates: list of (citation_string, text_excerpt) tuples

        Returns:
            list of {"citation": str, "score": int (0-10), "rationale": str}
        """
        if not self.enabled or not self.is_available():
            return [{"citation": c, "score": 5, "rationale": ""} for c, _ in candidates]

        # Format candidates
        candidate_text = ""
        for i, (cite, text) in enumerate(candidates):
            excerpt = text[:300] if len(text) > 300 else text
            candidate_text += f"\n[{i+1}] {cite}\n    {excerpt}\n"

        prompt = f"""You are a Swiss law expert. Score each candidate citation's relevance to this legal question.

Question: {query_en}

Candidates:{candidate_text}

For each candidate, score relevance from 0 (completely irrelevant) to 10 (directly answers the question).
Return a JSON array of objects: [{{"idx": 1, "score": 7, "rationale": "brief reason"}}, ...]

Return ONLY valid JSON array, no other text."""

        response = call_claude(prompt, timeout=90)
        if not response:
            return [{"citation": c, "score": 5, "rationale": ""} for c, _ in candidates]

        # Parse response
        try:
            # Find JSON array
            arr_match = re.search(r'\[.*\]', response, re.DOTALL)
            if arr_match:
                scores = json.loads(arr_match.group(0))
                result = []
                score_map = {item.get("idx", i+1): item for i, item in enumerate(scores)}
                for i, (cite, _) in enumerate(candidates):
                    item = score_map.get(i+1, {})
                    result.append({
                        "citation": cite,
                        "score": min(10, max(0, int(item.get("score", 5)))),
                        "rationale": item.get("rationale", ""),
                    })
                return result
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        return [{"citation": c, "score": 5, "rationale": ""} for c, _ in candidates]

    def expansion_decision(self, query_en: str, confirmed_citations: list[str],
                           legal_area: str = "") -> dict:
        """Decide if more citations are needed and suggest additional search queries.

        Returns dict with:
            - needs_expansion: bool
            - gap_description: str
            - additional_queries_de: list of German search queries
            - expected_additional: int
        """
        if not self.enabled or not self.is_available():
            return {"needs_expansion": False, "gap_description": "", "additional_queries_de": [], "expected_additional": 0}

        cite_list = "\n".join(f"  - {c}" for c in confirmed_citations[:30])
        prompt = f"""You are a Swiss law expert. Analyze whether this set of citations adequately covers the legal question.

Question: {query_en}
Legal area: {legal_area}

Currently confirmed citations ({len(confirmed_citations)} total):
{cite_list}

Analyze:
1. Are there obvious gaps in coverage? (missing statutory provisions, landmark cases, procedural rules)
2. What additional search queries (in German) would find missing citations?

Return JSON:
{{"needs_expansion": true/false, "gap_description": "what's missing", "additional_queries_de": ["query1", "query2"], "expected_additional": 5}}

Return ONLY valid JSON, no other text."""

        response = call_claude(prompt, timeout=60)
        parsed = _extract_json(response) if response else None
        if parsed:
            return {
                "needs_expansion": bool(parsed.get("needs_expansion", False)),
                "gap_description": parsed.get("gap_description", ""),
                "additional_queries_de": parsed.get("additional_queries_de", []),
                "expected_additional": int(parsed.get("expected_additional", 0)),
            }
        return {"needs_expansion": False, "gap_description": "", "additional_queries_de": [], "expected_additional": 0}

    def estimate_citation_count(self, query_en: str, score_distribution: list[float]) -> int:
        """Predict optimal citation count based on query and score distribution.

        Args:
            query_en: the query
            score_distribution: descending list of candidate scores

        Returns optimal count (int).
        """
        if not self.enabled or not self.is_available():
            return 25

        # Summarize score distribution
        n = len(score_distribution)
        top10 = score_distribution[:10] if n >= 10 else score_distribution
        score_summary = f"Total candidates: {n}, Top-10 scores: {[round(s, 2) for s in top10]}"
        if n > 20:
            score_summary += f", Score at rank 20: {score_distribution[19]:.2f}"
        if n > 40:
            score_summary += f", Score at rank 40: {score_distribution[39]:.2f}"

        prompt = f"""You are a Swiss law expert. Estimate how many legal citations a complete answer to this question requires.

Question: {query_en}

Retrieval score distribution: {score_summary}

Consider:
- Simple procedural questions may need 10-15 citations
- Complex substantive questions may need 25-45 citations
- Score gaps can indicate natural boundaries between relevant and irrelevant results

Return ONLY a single integer (e.g. "28"), no other text."""

        response = call_claude(prompt, timeout=30)
        if response:
            numbers = re.findall(r'\d+', response)
            if numbers:
                return max(5, min(50, int(numbers[0])))
        return 25
