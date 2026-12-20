"""裁判层单测：Schema 默认值、提示词的 JSON 约束（DeepSeek 兼容回归）、工厂返回可调用对象。"""

from __future__ import annotations

from types import SimpleNamespace

from liverag.judge import (
    ANSWERABILITY_PROMPT,
    CITATION_PROMPT,
    FAITHFULNESS_PROMPT,
    AnswerabilityVerdict,
    CitationVerdict,
    FaithfulnessVerdict,
    _format_payload,
    _format_question_payload,
    build_answerability_judge,
    build_judges,
)
from liverag.retrieve import Hit


def test_faithfulness_verdict_defaults():
    v = FaithfulnessVerdict(faithful=True)
    assert v.unsupported_claims == []
    assert v.reasoning == ""


def test_citation_verdict_defaults():
    v = CitationVerdict(all_supported=False)
    assert v.checked_citations == []
    assert v.invalid_citations == []
    assert v.problems == []


def test_answerability_verdict_defaults():
    v = AnswerabilityVerdict(answerable=False)
    assert v.missing == []
    assert v.reasoning == ""


def test_prompts_contain_json_keyword_for_deepseek_json_mode():
    # DeepSeek 的 response_format=json_object 要求提示词里出现 "json"/"JSON"
    assert "json" in FAITHFULNESS_PROMPT.lower()
    assert "json" in CITATION_PROMPT.lower()
    assert "json" in ANSWERABILITY_PROMPT.lower()


def test_format_payload_includes_context_question_answer():
    hits = [
        Hit(
            chunk_id="faq::0000",
            text="Have 1,000 followers",
            metadata={"chunk_id": "faq::0000", "title": "LIVE FAQ", "page_url": "u"},
        )
    ]
    payload = _format_payload("how many?", "1,000 [1]", hits)
    assert "[1] 标题：LIVE FAQ" in payload
    assert "how many?" in payload
    assert "1,000 [1]" in payload


def test_build_judges_returns_two_callables(monkeypatch):
    # 只验证「工厂返回可调用对象」，不触发任何网络调用
    settings = SimpleNamespace(
        llm_model="deepseek-v4-flash",
        llm_api_key="sk-test",
        llm_base_url="https://api.deepseek.com/v1",
    )
    judge_faith, judge_cite = build_judges(settings)
    assert callable(judge_faith)
    assert callable(judge_cite)


def test_build_answerability_judge_returns_callable():
    settings = SimpleNamespace(
        llm_model="deepseek-v4-flash",
        llm_api_key="sk-test",
        llm_base_url="https://api.deepseek.com/v1",
    )
    assert callable(build_answerability_judge(settings))


def test_format_question_payload_excludes_answer():
    hits = [
        Hit(chunk_id="faq::0000", text="Diamonds 会按人气发放", metadata={"chunk_id": "faq::0000", "title": "LIVE FAQ", "page_url": "u"})
    ]
    payload = _format_question_payload("Diamonds 怎么提现？", hits)
    assert "Diamonds 怎么提现？" in payload
    assert "正文：Diamonds 会按人气发放" in payload
    assert "答案：" not in payload  # 可答性裁判在生成答案之前跑


def test_format_question_payload_handles_empty_hits():
    payload = _format_question_payload("q", [])
    assert "（无参考资料）" in payload
