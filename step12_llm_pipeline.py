"""Step 12: LLM Pipeline — Translation, HyDE, Legal Concept Extraction, Verification.

Uses Helsinki-NLP/opus-mt-en-de for translation and Qwen2.5-7B for:
- Query translation (backup with legal nuance)
- Legal concept extraction
- Hypothetical answer generation (HyDE)
- Citation relevance verification
- Citation count estimation

Models loaded sequentially on 6GB GPU (load→use→unload each).

Run: python step12_llm_pipeline.py
"""

import re
import sys
from typing import Optional

import torch

from config import (
    MODELS_DIR, TRANSLATION_MODEL, LLM_MODEL,
    LLM_MAX_NEW_TOKENS, LLM_TEMPERATURE, LLM_VERIFICATION_THRESHOLD,
)
from utils import timed, clear_gpu, get_device, truncate_text


class TranslationPipeline:
    """EN→DE translation using Helsinki-NLP/opus-mt-en-de."""

    def __init__(self):
        self.model = None
        self.tokenizer = None

    def load(self):
        """Load translation model."""
        from transformers import MarianMTModel, MarianTokenizer

        model_path = MODELS_DIR / "opus-mt-en-de"
        if model_path.exists() and any(model_path.iterdir()):
            path = str(model_path)
        else:
            path = TRANSLATION_MODEL

        print(f"Loading translation model from {path}...")
        self.tokenizer = MarianTokenizer.from_pretrained(path)
        self.model = MarianMTModel.from_pretrained(path)
        device = get_device()
        self.model = self.model.to(device)
        print("  Translation model loaded.")

    def unload(self):
        """Unload to free memory."""
        del self.model, self.tokenizer
        self.model = None
        self.tokenizer = None
        clear_gpu()

    def translate(self, text: str) -> str:
        """Translate English text to German."""
        if self.model is None:
            self.load()

        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=512, num_beams=4
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def translate_batch(self, texts: list[str]) -> list[str]:
        """Translate a batch of texts."""
        if self.model is None:
            self.load()

        results = []
        for text in texts:
            results.append(self.translate(text))
        return results


class LLMPipeline:
    """LLM pipeline using Qwen2.5-7B-Instruct GPTQ-Int4."""

    def __init__(self):
        self.model = None
        self.tokenizer = None

    def load(self):
        """Load the LLM."""
        from transformers import AutoTokenizer, AutoModelForCausalLM

        model_path = MODELS_DIR / "qwen2.5-7b-instruct-gptq-int4"
        if model_path.exists() and any(model_path.iterdir()):
            path = str(model_path)
        else:
            path = LLM_MODEL

        print(f"Loading LLM from {path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            device_map="auto",
            torch_dtype="auto",
        )
        print("  LLM loaded.")

    def unload(self):
        """Unload to free memory."""
        del self.model, self.tokenizer
        self.model = None
        self.tokenizer = None
        clear_gpu()

    def generate(self, prompt: str, max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
        """Generate text from a prompt using chat template."""
        if self.model is None:
            self.load()

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=LLM_TEMPERATURE,
                do_sample=LLM_TEMPERATURE > 0,
                top_p=0.9,
            )

        # Decode only the generated part
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def translate_query(self, query: str) -> str:
        """Translate with legal nuance using LLM."""
        prompt = (
            "Translate this legal question from English to German. "
            "Preserve all legal terminology precisely.\n\n"
            f"Question: {query}\n\n"
            "German translation:"
        )
        return self.generate(prompt, max_new_tokens=256)

    def extract_legal_concepts(self, query: str) -> dict:
        """Extract legal concepts, areas, and provisions from query."""
        prompt = (
            "Extract the key legal concepts from this Swiss law question. "
            "Output a JSON object with these fields:\n"
            '- "legal_area": the area of law (e.g., "contract law", "constitutional law")\n'
            '- "concepts": list of key legal concepts\n'
            '- "provisions": list of likely relevant Swiss legal provisions '
            '(e.g., "Art. 8 BV", "Art. 41 OR")\n'
            '- "keywords_de": German keywords for searching\n\n'
            f"Question: {query}\n\n"
            "JSON:"
        )
        response = self.generate(prompt, max_new_tokens=300)

        # Try to parse JSON from response
        import json
        try:
            # Find JSON in response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except (json.JSONDecodeError, AttributeError):
            pass

        return {
            "legal_area": "",
            "concepts": [],
            "provisions": [],
            "keywords_de": [],
            "raw_response": response,
        }

    def generate_hyde_answer(self, query: str) -> str:
        """Generate a hypothetical answer (HyDE) for retrieval boost."""
        prompt = (
            "You are a Swiss law expert. Write a short answer to this legal question "
            "in German, citing the most relevant Swiss legal provisions and court decisions. "
            "Include specific citations like 'BGE xxx', 'Art. xx ZGB/OR/BV', "
            "and docket numbers like '1C_100/2020'.\n\n"
            f"Question: {query}\n\n"
            "Answer (in German):"
        )
        return self.generate(prompt, max_new_tokens=400)

    def verify_citation(self, query: str, citation: str, text: str) -> float:
        """Score citation relevance on a 0-10 scale."""
        text_excerpt = truncate_text(text, 500)
        prompt = (
            "Rate how relevant this Swiss legal source is to the given question. "
            "Score from 0 (completely irrelevant) to 10 (directly answers the question).\n\n"
            f"Question: {query}\n\n"
            f"Citation: {citation}\n"
            f"Text: {text_excerpt}\n\n"
            "Relevance score (just the number 0-10):"
        )
        response = self.generate(prompt, max_new_tokens=20)

        # Extract score
        numbers = re.findall(r'\d+', response)
        if numbers:
            score = int(numbers[0])
            return min(score, 10) / 10.0
        return 0.0

    def estimate_citation_count(self, query: str) -> int:
        """Estimate how many citations a thorough answer requires."""
        prompt = (
            "For this Swiss law question, estimate how many legal citations "
            "(statutes + court decisions) a thorough answer would need. "
            "Answer with just a number between 1 and 30.\n\n"
            f"Question: {query}\n\n"
            "Number of citations:"
        )
        response = self.generate(prompt, max_new_tokens=10)

        numbers = re.findall(r'\d+', response)
        if numbers:
            count = int(numbers[0])
            return max(1, min(count, 30))
        return 10  # default


@timed
def test_pipelines():
    """Test translation and LLM pipelines."""
    query = "What are the legal requirements for a valid contract in Switzerland?"

    # Test translation
    print("\n--- Translation Pipeline ---")
    translator = TranslationPipeline()
    translator.load()
    translated = translator.translate(query)
    print(f"  EN: {query}")
    print(f"  DE: {translated}")
    translator.unload()

    # Test LLM
    print("\n--- LLM Pipeline ---")
    llm = LLMPipeline()
    llm.load()

    print("\n  Translation:")
    llm_translated = llm.translate_query(query)
    print(f"    {llm_translated}")

    print("\n  Legal concepts:")
    concepts = llm.extract_legal_concepts(query)
    for k, v in concepts.items():
        if k != "raw_response":
            print(f"    {k}: {v}")

    print("\n  HyDE answer:")
    hyde = llm.generate_hyde_answer(query)
    print(f"    {hyde[:300]}...")

    print("\n  Citation count estimate:")
    count = llm.estimate_citation_count(query)
    print(f"    {count} citations")

    print("\n  Verification:")
    score = llm.verify_citation(
        query,
        "Art. 1 OR",
        "Art. 1 OR regelt den Abschluss des Vertrages. "
        "Zum Abschlusse eines Vertrages ist die übereinstimmende "
        "gegenseitige Willensäusserung der Parteien erforderlich.",
    )
    print(f"    Score: {score:.2f}")

    llm.unload()
    print("\nLLM pipeline test complete.")


def main():
    print("=" * 70)
    print("  Step 12: LLM Pipeline")
    print("=" * 70)
    test_pipelines()


if __name__ == "__main__":
    main()
