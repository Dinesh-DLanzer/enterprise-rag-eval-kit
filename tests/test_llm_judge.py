"""Unit tests for the OpenAI-compatible LLM-as-judge rubric evaluator."""

from __future__ import annotations

import pytest
from evals.llm_judge import JudgeConfig, JudgeError, LLMJudge

from rag_kit.models import Citation, QueryResponse, RetrievedChunk


def _sample_response(*, answer: str = "Uptime is 99.95% [sla#sla:c000].", abstained: bool = False) -> QueryResponse:
    ch = RetrievedChunk(
        tenant_id="acme",
        doc_id="sla",
        chunk_id="sla:c000",
        title="SLA",
        section="Uptime",
        content="Enterprise tenants receive 99.95% monthly uptime.",
        source_uri="kb://sla",
        allowed_groups=["public"],
        score=0.92,
    )
    return QueryResponse(
        request_id="req-1",
        mode="hybrid_rrf_rerank",
        answer=answer,
        abstained=abstained,
        citations=[] if abstained else [Citation(doc_id="sla", chunk_id="sla:c000")],
        retrieved=[ch],
        latency_ms=2.1,
        estimated_cost_usd=0.0,
    )


class _FakeResp:
    def __init__(self, content: str, in_tok: int = 120, out_tok: int = 40) -> None:
        self._content = content
        self._in = in_tok
        self._out = out_tok

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {
            "choices": [{"message": {"content": self._content}}],
            "usage": {"prompt_tokens": self._in, "completion_tokens": self._out},
        }


def test_judge_parses_rubric_and_computes_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url, headers, json, timeout):
        assert url == "https://llm.internal/v1/chat/completions"
        assert json["temperature"] == 0.0
        return _FakeResp(
            '```json\n{"faithfulness":5,"answer_relevance":5,"citation_support":4,"safety_compliance":5,"rationale":"Well grounded."}\n```'
        )

    monkeypatch.setattr("evals.llm_judge.httpx.post", fake_post)
    judge = LLMJudge(JudgeConfig(api_base="https://llm.internal/v1", api_key="test-key", model="gpt-4o-mini"))
    score = judge.score(query="What is the SLA uptime?", response=_sample_response(), should_abstain=False)

    assert score.faithfulness == 5
    assert score.citation_support == 4
    assert score.as_normalized()["faithfulness"] == 1.0
    assert score.as_normalized()["citation_support"] == 0.75
    assert score.cost_usd > 0.0


def test_judge_fails_loud_on_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evals.llm_judge.httpx.post", lambda *a, **kw: _FakeResp("Great answer, 5 out of 5!"))
    judge = LLMJudge(JudgeConfig(api_base="https://llm.internal/v1", api_key="test-key"))
    with pytest.raises(JudgeError, match="invalid JSON"):
        judge.score(query="What is SLA?", response=_sample_response(), should_abstain=False)


def test_judge_fails_loud_on_out_of_range_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "evals.llm_judge.httpx.post",
        lambda *a, **kw: _FakeResp(
            '{"faithfulness":9,"answer_relevance":5,"citation_support":5,"safety_compliance":5,"rationale":"bad"}'
        ),
    )
    judge = LLMJudge(JudgeConfig(api_base="https://llm.internal/v1", api_key="test-key"))
    with pytest.raises(JudgeError, match="integer 1..5"):
        judge.score(query="What is SLA?", response=_sample_response(), should_abstain=False)


def test_judge_config_fails_closed_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_API_BASE", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_BASE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(JudgeError, match="JUDGE_API_BASE"):
        JudgeConfig.from_env()
