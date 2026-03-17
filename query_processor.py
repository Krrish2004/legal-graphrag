"""Cross-lingual query processing for EN→DE legal retrieval.

Replaces the broken approach of applying German stemming to English queries.
Uses Claude for primary translation + opus-mt as backup.
Extracts explicit citations from query text via regex.
"""

import re
from typing import Optional

from utils import BGE_PATTERN, DOCKET_PATTERN, ARTICLE_PATTERN

# French/Italian → German law code mapping for common Swiss federal laws
LAW_CODE_ALIASES = {
    # French → German
    "LAI": "IVG",       # Loi sur l'assurance-invalidité → Invalidenversicherungsgesetz
    "LAVS": "AHVG",     # Loi sur l'AVS → AHV-Gesetz
    "LPGA": "ATSG",     # Loi partie générale → Allg. Teil Sozialversicherungsrecht
    "LTF": "BGG",       # Loi sur le Tribunal fédéral → Bundesgerichtsgesetz
    "CC": "ZGB",        # Code civil → Zivilgesetzbuch
    "CO": "OR",         # Code des obligations → Obligationenrecht
    "CP": "StGB",       # Code pénal → Strafgesetzbuch
    "CPP": "StPO",      # Code de procédure pénale → Strafprozessordnung
    "CPC": "ZPO",       # Code de procédure civile → Zivilprozessordnung
    "Cst": "BV",        # Constitution → Bundesverfassung
    "LEtr": "AIG",      # Loi sur les étrangers → Ausländer- und Integrationsgesetz
    "LN": "BüG",        # Loi sur la nationalité → Bürgerrechtsgesetz
    "PA": "VwVG",       # Procédure administrative → Verwaltungsverfahrensgesetz
    "LACI": "AVIG",     # Loi assurance-chômage → Arbeitslosenversicherungsgesetz
    "LAA": "UVG",       # Loi assurance-accidents → Unfallversicherungsgesetz
    "LAMal": "KVG",     # Loi assurance-maladie → Krankenversicherungsgesetz
    "LPP": "BVG",       # Loi prévoyance professionnelle → Berufliche Vorsorge
    "LTAF": "VGG",      # Loi Tribunal administratif fédéral
    "LIFD": "DBG",      # Loi impôt fédéral direct → Direkte Bundessteuer
    "LHID": "StHG",     # Loi harmonisation impôts → Steuerharmonisierungsgesetz
    # Italian → German
    "LAI_it": "IVG",
    "LAVS_it": "AHVG",
    # English approximations sometimes used in queries
    "CPLR": "ZPO",
    "SCC": "ZGB",
    "SCO": "OR",
}


class CrossLingualQueryProcessor:
    """Process English legal queries for German corpus retrieval."""

    def __init__(self, claude_agent=None, translator=None):
        """
        Args:
            claude_agent: ClaudeLegalAgent instance (or None to skip Claude)
            translator: TranslationPipeline instance (or None to skip MT)
        """
        self.claude_agent = claude_agent
        self.translator = translator

    def process(self, query_en: str) -> dict:
        """Process a single English query into retrieval-ready form.

        Returns dict with:
            - query_en: original English query
            - query_de: best German translation
            - mt_de: opus-mt backup translation
            - claude_analysis: full Claude analysis dict (or None)
            - bm25_queries: list of (name, query_text) for BM25 search
            - semantic_queries: list of query texts for embedding search
            - explicit_citations: citations mentioned directly in query text
            - hyde_text: hypothetical German analysis (no citations)
            - expected_types: predicted citation type distribution
            - estimated_count: predicted number of citations
        """
        result = {
            "query_en": query_en,
            "query_de": "",
            "mt_de": "",
            "claude_analysis": None,
            "bm25_queries": [],
            "semantic_queries": [],
            "explicit_citations": [],
            "query_parent_citations": [],
            "hyde_text": "",
            "expected_types": {"articles": 0.6, "bge": 0.3, "docket": 0.1},
            "estimated_count": 25,
        }

        # 1. Extract explicit citations from query text
        result["explicit_citations"] = self._extract_query_citations(query_en)
        result["query_parent_citations"] = self._extract_parent_citations(query_en)

        # 2. Claude analysis (primary path)
        claude_analysis = None
        if self.claude_agent:
            claude_analysis = self.claude_agent.query_analysis(query_en)
            result["claude_analysis"] = claude_analysis

            if claude_analysis.get("translation_de"):
                result["query_de"] = claude_analysis["translation_de"]
            result["expected_types"] = claude_analysis.get("expected_types", result["expected_types"])
            result["estimated_count"] = claude_analysis.get("estimated_count", 25)

        # 3. opus-mt backup translation
        if self.translator:
            try:
                result["mt_de"] = self.translator.translate(query_en)
            except Exception:
                result["mt_de"] = ""

        # If no Claude translation, use MT
        if not result["query_de"] and result["mt_de"]:
            result["query_de"] = result["mt_de"]

        # 4. HyDE generation
        if self.claude_agent:
            legal_area = claude_analysis.get("legal_area", "") if claude_analysis else ""
            result["hyde_text"] = self.claude_agent.generate_hyde(query_en, legal_area)

        # 5. Build BM25 query variants
        result["bm25_queries"] = self._build_bm25_queries(
            query_en, result["query_de"], result["mt_de"],
            claude_analysis, result["explicit_citations"]
        )

        # 6. Build semantic query variants
        result["semantic_queries"] = self._build_semantic_queries(
            query_en, result["query_de"], result["hyde_text"]
        )

        return result

    def _extract_parent_citations(self, query: str) -> list[str]:
        """Extract parent-level citation strings for graph seed lookup.

        Returns deduplicated parent citations like 'Art. 221 StPO', 'BGE 137 IV 122'.
        Applies FR/IT → DE law code mapping.
        """
        parents = set()

        # Article parents
        for m in ARTICLE_PATTERN.finditer(query):
            art_num = m.group(1)
            law_code = m.group(2)
            # Map to German abbreviation if needed
            de_code = LAW_CODE_ALIASES.get(law_code, law_code)
            parents.add(f"Art. {art_num} {de_code}")
            # Also keep original if different (might exist)
            if de_code != law_code:
                parents.add(f"Art. {art_num} {law_code}")

        # BGE parents
        for m in BGE_PATTERN.finditer(query):
            parents.add(f"BGE {m.group(1)} {m.group(2)} {m.group(3)}")

        # Docket parents
        for m in DOCKET_PATTERN.finditer(query):
            parents.add(f"{m.group(1)}_{m.group(2)}/{m.group(3)}")

        return sorted(parents)

    def _extract_query_citations(self, query: str) -> list[str]:
        """Extract citations explicitly mentioned in the query text."""
        citations = []

        # Full article citations (e.g., "Art. 221 Abs. 1 lit. b StPO")
        for m in re.finditer(
            r'Art\.\s*\d+[a-z]?\s+(?:(?:Abs|lit|Ziff|Bst|al|cpv)\.\s*\S+\s+)*[A-Z][A-Za-z]+',
            query
        ):
            citations.append(m.group(0).strip())

        # BGE citations
        for m in re.finditer(r'BGE\s+\d+\s+[IVX]+\s+\d+(?:\s+[ES]\.\s*[\d.]+)?', query):
            citations.append(m.group(0).strip())

        # Docket citations
        for m in re.finditer(r'\d[A-Z][_./]\d+/\d{4}(?:\s+[ES]\.\s*[\d.]+)?', query):
            citations.append(m.group(0).strip())

        return citations

    def _build_bm25_queries(self, query_en: str, query_de: str, mt_de: str,
                            claude_analysis: Optional[dict],
                            explicit_citations: list[str]) -> list[tuple[str, str]]:
        """Build BM25 search query variants.

        Returns list of (signal_name, query_text) tuples.
        """
        queries = []

        # Direct citation code search (highest precision)
        if explicit_citations:
            # Search for the citation codes themselves
            code_query = " ".join(explicit_citations)
            queries.append(("direct_citation", code_query))

        # Primary DE translation
        if query_de:
            queries.append(("bm25_de", query_de))

        # MT backup (if different from Claude)
        if mt_de and mt_de != query_de:
            queries.append(("bm25_mt_de", mt_de))

        # Claude search variants
        if claude_analysis and claude_analysis.get("search_queries_de"):
            for i, sq in enumerate(claude_analysis["search_queries_de"][:3]):
                queries.append((f"bm25_variant_{i}", sq))

        # Key concepts as a single query
        if claude_analysis and claude_analysis.get("key_concepts"):
            concept_query = " ".join(claude_analysis["key_concepts"])
            queries.append(("bm25_concepts", concept_query))

        # Fallback: use English query directly (BGE-M3 handles multilingual)
        if not queries:
            queries.append(("bm25_en_fallback", query_en))

        return queries

    def _build_semantic_queries(self, query_en: str, query_de: str,
                                hyde_text: str) -> list[str]:
        """Build semantic search queries for embedding."""
        queries = [query_en]  # Always include English

        if query_de:
            queries.append(query_de)

        if hyde_text:
            # Truncate HyDE to reasonable length
            queries.append(hyde_text[:1000])

        return queries
