"""生成层单测：引用抽取、上下文拼装、无依据兜底、无答案哨兵协议、以及用假 LLM 跑通生成路径（0 网络）。"""

from __future__ import annotations

from types import SimpleNamespace

from liverag.generate import (
    FALLBACK_IN_SCOPE_GAP,
    FALLBACK_OUT_OF_SCOPE,
    NO_ANSWER_SENTINEL,
    STATUS_ANSWERED,
    STATUS_IN_SCOPE_GAP,
    STATUS_NO_EVIDENCE,
    STATUS_OUT_OF_SCOPE,
    SYSTEM_PROMPT,
    Answer,
    answer_question,
    build_context_block,
    build_user_prompt,
    extract_citations,
    parse_no_answer,
)
from liverag.retrieve import Hit


def _hit(chunk_id: str, text: str, **meta) -> Hit:
    m = {"chunk_id": chunk_id, "title": "LIVE FAQ", "heading": "Who can use LIVE", "page_url": "https://example.test/faq"}
    m.update(meta)
    return Hit(chunk_id=chunk_id, text=text, metadata=m)


class _FakeLLM:
    """返回固定文本的假模型；记录收到的消息。"""

    def __init__(self, content: str):
        self._content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self._content)


# --------------------------------------------------------------------------- #
def test_extract_citations_dedupes_and_keeps_order():
    assert extract_citations("结论见 [2]，补充 [1][2]，再看 [10]。") == [2, 1, 10]


def test_extract_citations_handles_empty():
    assert extract_citations("") == []
    assert extract_citations(None) == []


def test_build_context_block_numbers_sources():
    block = build_context_block([_hit("a", "body one"), _hit("b", "body two")])
    assert "[1] 标题：LIVE FAQ" in block
    assert "[2] 标题：LIVE FAQ" in block
    assert "正文：body one" in block
    assert "https://example.test/faq" in block


def test_build_user_prompt_contains_question_and_context():
    prompt = build_user_prompt("多少粉丝？", [_hit("a", "1,000 followers")])
    assert "多少粉丝？" in prompt
    assert "1,000 followers" in prompt
    assert "参考资料" in prompt


# --------------------------------------------------------------------------- #
def test_answer_question_without_hits_falls_back_without_llm():
    ans = answer_question("any question", [])
    assert isinstance(ans, Answer)
    assert ans.used_llm is False
    assert ans.status == STATUS_NO_EVIDENCE
    assert "未找到相关依据" in ans.text
    assert ans.citations == []


def test_answer_question_uses_injected_llm_and_extracts_citations():
    llm = _FakeLLM(" You need 1,000 followers [1]. ")
    ans = answer_question("How many followers?", [_hit("a", "Have 1,000 followers")], llm=llm)
    assert ans.used_llm is True
    assert ans.status == STATUS_ANSWERED
    assert ans.text == "You need 1,000 followers [1]."  # 已 strip
    assert ans.citations == [1]
    assert ans.is_gap is False
    assert len(llm.calls) == 1


def test_answer_question_requires_llm_or_settings():
    import pytest

    with pytest.raises(ValueError):
        answer_question("q", [_hit("a", "x")])


# --------------------------------- 无答案哨兵协议 --------------------------------- #
def test_parse_no_answer_returns_none_for_normal_answer():
    assert parse_no_answer("你需要在开播前达到 1,000 粉丝 [1]。") is None
    assert parse_no_answer("") is None
    assert parse_no_answer(None) is None


def test_parse_no_answer_reads_out_of_scope():
    text = f"{NO_ANSWER_SENTINEL}\nSCOPE: out_of_scope\nREASON: 这与 TikTok LIVE 无关"
    assert parse_no_answer(text) == {"scope": "out_of_scope", "reason": "这与 TikTok LIVE 无关"}


def test_parse_no_answer_reads_in_scope():
    text = f"{NO_ANSWER_SENTINEL}\nSCOPE: in_scope\nREASON: 缺 Diamonds 兑换比例"
    assert parse_no_answer(text) == {"scope": "in_scope", "reason": "缺 Diamonds 兑换比例"}


def test_parse_no_answer_defaults_to_in_scope_when_scope_missing():
    # 解析失败宁可多记缺口（in_scope），也不要把真实缺口误判成"超范围"
    assert parse_no_answer(f"{NO_ANSWER_SENTINEL}\nREASON: 不确定") == {"scope": "in_scope", "reason": "不确定"}


def test_answer_question_out_of_scope_returns_fallback_and_status():
    ans = answer_question(
        "明天天气如何？",
        [_hit("a", "irrelevant")],
        llm=_FakeLLM(f"{NO_ANSWER_SENTINEL}\nSCOPE: out_of_scope\nREASON: 与 TikTok LIVE 无关"),
    )
    assert ans.status == STATUS_OUT_OF_SCOPE
    assert ans.text == FALLBACK_OUT_OF_SCOPE
    assert ans.citations == []
    assert ans.used_llm is True
    assert ans.is_gap is False


def test_answer_question_in_scope_gap_returns_fallback_and_marks_gap():
    ans = answer_question(
        "Diamonds 怎么提现？",
        [_hit("a", "Diamonds 会按人气发放")],
        llm=_FakeLLM(f"{NO_ANSWER_SENTINEL}\nSCOPE: in_scope\nREASON: 缺兑换比例"),
    )
    assert ans.status == STATUS_IN_SCOPE_GAP
    assert ans.text == FALLBACK_IN_SCOPE_GAP
    assert ans.gap_reason == "缺兑换比例"
    assert ans.is_gap is True


def test_answer_to_dict_shape():
    ans = answer_question("q", [_hit("a", "x")], llm=_FakeLLM("ok [1]"))
    d = ans.to_dict()
    assert set(d) == {"question", "answer", "status", "citations", "used_llm", "gap_reason", "contexts"}
    assert d["used_llm"] is True
    assert d["status"] == STATUS_ANSWERED
    assert d["contexts"][0]["n"] == 1
    assert d["contexts"][0]["chunk_id"] == "a"


def test_answer_to_dict_shape_on_fallback():
    d = answer_question("q", []).to_dict()
    assert d["used_llm"] is False
    assert d["status"] == STATUS_NO_EVIDENCE
    assert d["contexts"] == []


def test_system_prompt_mentions_citation_language_and_no_fabrication():
    assert "[1]" in SYSTEM_PROMPT
    assert "语言" in SYSTEM_PROMPT
    assert "编造" in SYSTEM_PROMPT
    # 哨兵协议必须写进系统提示词，否则模型不知道如何表达「答不上来」
    assert NO_ANSWER_SENTINEL in SYSTEM_PROMPT
    assert "out_of_scope" in SYSTEM_PROMPT
    assert "in_scope" in SYSTEM_PROMPT
