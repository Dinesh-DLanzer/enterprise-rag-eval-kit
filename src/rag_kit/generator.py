"""Answer generation with untrusted-chunk delimiting, abstention, and strict citation verification."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from rag_kit.errors import GenerationError
from rag_kit.models import Citation, GenerationResult, RetrievedChunk
from rag_kit.rrf import tokenize_terms
from rag_kit.security import (
    INJECTION_DEFENSE_PREAMBLE,
    detect_prompt_injection,
    wrap_untrusted_chunk,
)

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)#([A-Za-z0-9_.:-]+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

ABSTENTION_TEXT = (
    "I don't have enough authorized evidence in the knowledge base to answer this question."
)


class AnswerGenerator(Protocol):
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult: ...


def verify_citations(answer: str, retrieved: list[RetrievedChunk]) -> tuple[list[Citation], list[str]]:
    """Keep only citations that actually exist in the retrieved context; report hallucinated refs."""
    lookup = {(c.doc_id, c.chunk_id): c for c in retrieved}
    valid: list[Citation] = []
    invalid: list[str] = []
    seen: set[tuple[str, str]] = set()
    for doc_id, chunk_id in _CITATION_RE.findall(answer):
        key = (doc_id, chunk_id)
        if key in lookup:
            if key not in seen:
                seen.add(key)
                ch = lookup[key]
                valid.append(
                    Citation(
                        doc_id=ch.doc_id,
                        chunk_id=ch.chunk_id,
                        section=ch.section,
                        source_uri=ch.source_uri,
                        snippet=ch.content[:180],
                    )
                )
        else:
            invalid.append(f"{doc_id}#{chunk_id}")
    return valid, invalid


class DeterministicExtractiveGenerator:
    """Zero-API-key grounded generator that extracts highest-overlap safe sentences & cites them."""

    def __init__(self, min_score: float = 0.18, min_term_overlap: int = 1, min_coverage: float = 0.34) -> None:
        self.min_score = min_score
        self.min_term_overlap = min_term_overlap
        self.min_coverage = min_coverage

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks or max(c.score for c in chunks) < self.min_score:
            return GenerationResult(answer=ABSTENTION_TEXT, citations=[], abstained=True)

        q_terms = set(tokenize_terms(query))
        candidates: list[tuple[float, RetrievedChunk, str]] = []
        for rank_idx, ch in enumerate(chunks[:3]):
            # Defense-in-depth: never extract sentences verbatim from chunks flagged for prompt injection
            if ch.injection_flagged or detect_prompt_injection(ch.content):
                continue
            for sent in _SENTENCE_SPLIT.split(ch.content.strip()):
                s_clean = sent.strip()
                if not s_clean or len(s_clean) < 12:
                    continue
                s_terms = set(tokenize_terms(s_clean))
                overlap = len(q_terms & s_terms)
                coverage = overlap / max(1, len(q_terms))
                min_req = self.min_term_overlap if len(q_terms) <= 2 else max(2, self.min_term_overlap)
                if overlap >= min_req and coverage >= self.min_coverage:
                    score = coverage + 0.15 / (rank_idx + 1)
                    candidates.append((score, ch, s_clean))

        if not candidates:
            return GenerationResult(answer=ABSTENTION_TEXT, citations=[], abstained=True)

        candidates.sort(key=lambda x: -x[0])
        selected: list[str] = []
        seen_text: set[str] = set()
        for _, ch, sent in candidates:
            norm = sent.lower()
            if norm in seen_text:
                continue
            seen_text.add(norm)
            selected.append(f"{sent} [{ch.doc_id}#{ch.chunk_id}]")
            if len(selected) >= 2:
                break

        answer = " ".join(selected)
        citations, invalid = verify_citations(answer, chunks)
        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=False,
            invalid_citations=invalid,
            estimated_cost_usd=0.0,
            input_tokens=max(1, len(query.split()) + sum(len(c.content.split()) for c in chunks[:3])),
            output_tokens=len(answer.split()),
        )


class OpenAICompatibleGenerator:
    """Calls any OpenAI-compatible `/v1/chat/completions` endpoint with injection defense & citation verification."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        *,
        min_score: float = 0.18,
        cost_in_per_1k: float = 0.00015,
        cost_out_per_1k: float = 0.0006,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.min_score = min_score
        self.cost_in_per_1k = cost_in_per_1k
        self.cost_out_per_1k = cost_out_per_1k
        self.timeout_s = timeout_s

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks or max(c.score for c in chunks) < self.min_score:
            return GenerationResult(answer=ABSTENTION_TEXT, citations=[], abstained=True)

        context = "\n\n".join(
            wrap_untrusted_chunk(c.doc_id, c.chunk_id, c.section, c.content) for c in chunks
        )
        system = (
            f"{INJECTION_DEFENSE_PREAMBLE}\n"
            f"Answer concisely using ONLY the retrieved chunks. If the chunks do not contain the answer, "
            f'reply exactly: "{ABSTENTION_TEXT}"'
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"},
            ],
        }
        try:
            resp = httpx.post(
                f"{self.api_base}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            body = resp.json()
            answer = body["choices"][0]["message"]["content"].strip()
            usage = body.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
        except Exception as exc:
            raise GenerationError(f"LLM generation call failed: {exc}") from exc

        abstained = ABSTENTION_TEXT.lower()[:35] in answer.lower()
        citations, invalid = verify_citations(answer, chunks)
        cost = round((in_tok / 1000.0) * self.cost_in_per_1k + (out_tok / 1000.0) * self.cost_out_per_1k, 6)
        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=abstained,
            invalid_citations=invalid,
            estimated_cost_usd=cost,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
