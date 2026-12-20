"""编排图单测：薄包装 + 条件路由（全程离线，0 网络、不需要 Key）。

思路：用假的 `retrieve_fn / answer_fn / record_fn / judge_fn` 驱动图，只验证「编排」是否正确：
  · 阶段 1：非缺口状态 → 不写台账；命中 in_scope_gap → 调用一次 record_gap；
  · 阶段 2：裁判**仅在缺口态**才被调用；裁判判「答得上」则不记账；裁判不可用则保守记账；
  · 问题 / 模式 / top_k 正确透传到各节点。
"""

from __future__ import annotations

from types import SimpleNamespace

from liverag import graph as graphmod
from liverag.retrieve import Hit


def _hit(chunk_id: str = "faq::0000") -> Hit:
    return Hit(
        chunk_id,
        "body",
        {"chunk_id": chunk_id, "title": "LIVE FAQ", "heading": "H", "page_url": "u"},
        score=0.1,
    )


class _FakeAnswer:
    """假的 Answer：只要带 to_dict() 就能被节点接受。"""

    def __init__(self, status: str, gap_reason: str = ""):
        self._d = {
            "status": status,
            "text": "（答案）",
            "citations": [],
            "gap_reason": gap_reason,
            "hits": [],
        }

    def to_dict(self) -> dict:
        return dict(self._d)


def _build(status: str, gap_reason: str = ""):
    """用假件构建图，并记录调用情况。"""
    hits = [_hit()]
    calls: dict = {}

    def retrieve_fn(question, mode, top_k):
        calls["retrieve"] = (question, mode, top_k)
        return hits

    def answer_fn(question, h):
        calls["answer"] = (question, h)
        return _FakeAnswer(status, gap_reason)

    def record_fn(question, h, mode, reason):
        calls["record"] = (question, mode, reason, h)
        return {"question": question, "status": "open", "asked_count": 1, "reason": reason}

    graph = graphmod.build_graph(
        SimpleNamespace(),
        retrieve_fn=retrieve_fn,
        answer_fn=answer_fn,
        record_fn=record_fn,
    )
    return graph, calls, hits


# --------------------------------------------------------------------------- #
def test_answered_does_not_record_gap():
    graph, calls, _ = _build("answered")
    out = graphmod.ask(graph, "q1", mode="hybrid", top_k=5)

    assert out["answer"]["status"] == "answered"
    assert out["gap"] is None                 # 未走 record_gap 节点
    assert "record" not in calls
    assert calls["retrieve"] == ("q1", "hybrid", 5)
    assert calls["answer"][0] == "q1"


def test_in_scope_gap_records_and_returns_gap():
    graph, calls, hits = _build("in_scope_gap", gap_reason="缺兑换比例")
    out = graphmod.ask(graph, "Diamonds 怎么提现？")

    assert out["answer"]["status"] == "in_scope_gap"
    assert out["gap"] is not None
    assert out["gap"]["status"] == "open"
    assert out["gap"]["reason"] == "缺兑换比例"
    # record_fn 拿到：问题 / 召回片段 / 模式 / 哨兵给出的原因
    assert calls["record"] == ("Diamonds 怎么提现？", "hybrid", "缺兑换比例", hits)


def test_out_of_scope_does_not_record():
    graph, calls, _ = _build("out_of_scope")
    out = graphmod.ask(graph, "世界杯冠军是谁？")

    assert out["answer"]["status"] == "out_of_scope"
    assert out["gap"] is None
    assert "record" not in calls


def test_no_evidence_does_not_record():
    graph, calls, _ = _build("no_evidence")
    out = graphmod.ask(graph, "q")

    assert out["gap"] is None
    assert "record" not in calls


def test_defaults_mode_and_top_k_are_passed_through():
    graph, calls, _ = _build("answered")
    graphmod.ask(graph, "q")                  # 不传 mode / top_k

    assert calls["retrieve"] == ("q", "hybrid", None)


# --------------------------------------------------------------------------- #
# 阶段 2：可答性裁判接成条件边（仅缺口态才跑）
# --------------------------------------------------------------------------- #
class _FakeVerdict:
    """假的 AnswerabilityVerdict：带 model_dump()，用于验证状态归一化。"""

    def __init__(self, answerable: bool, missing: list | None = None, reasoning: str = ""):
        self._d = {"answerable": answerable, "missing": missing or [], "reasoning": reasoning}

    def model_dump(self) -> dict:
        return dict(self._d)


def _build_phase2(status: str, *, answerable: bool = False, judge_none: bool = False, gap_reason: str = ""):
    """构建**带裁判**的图；`judge_none=True` 模拟裁判不可用（返回 None）。"""
    hits = [_hit()]
    calls: dict = {}

    def retrieve_fn(question, mode, top_k):
        calls["retrieve"] = (question, mode, top_k)
        return hits

    def answer_fn(question, h):
        calls["answer"] = (question, h)
        return _FakeAnswer(status, gap_reason)

    def record_fn(question, h, mode, reason):
        calls["record"] = (question, mode, reason, h)
        return {"question": question, "status": "open", "asked_count": 1, "reason": reason}

    def judge_fn(question, h):
        calls["judge"] = (question, h)
        return None if judge_none else _FakeVerdict(answerable)

    graph = graphmod.build_graph(
        SimpleNamespace(),
        retrieve_fn=retrieve_fn,
        answer_fn=answer_fn,
        record_fn=record_fn,
        judge_fn=judge_fn,
    )
    return graph, calls, hits


def test_judge_not_called_when_answered():
    """非缺口状态：裁判节点根本不执行（省一次 LLM 计费）。"""
    graph, calls, _ = _build_phase2("answered")
    out = graphmod.ask(graph, "How many followers?")

    assert "judge" not in calls
    assert out["verdict"] is None
    assert out["gap"] is None
    assert "record" not in calls


def test_judge_not_called_when_out_of_scope():
    graph, calls, _ = _build_phase2("out_of_scope")
    out = graphmod.ask(graph, "世界杯冠军是谁？")

    assert "judge" not in calls
    assert out["verdict"] is None
    assert "record" not in calls


def test_judge_confirms_gap_records():
    """裁判确认「资料确实不够」→ 正常记账。"""
    graph, calls, hits = _build_phase2("in_scope_gap", answerable=False, gap_reason="缺兑换比例")
    out = graphmod.ask(graph, "Diamonds 怎么提现？")

    assert calls["judge"] == ("Diamonds 怎么提现？", hits)   # 裁判只被调用一次
    assert out["verdict"]["answerable"] is False
    assert out["gap"] is not None
    assert calls["record"] == ("Diamonds 怎么提现？", "hybrid", "缺兑换比例", hits)


def test_judge_contradiction_skips_record():
    """裁判判「其实答得上」→ 认定为哨兵误报，不记账。"""
    graph, calls, _ = _build_phase2("in_scope_gap", answerable=True)
    out = graphmod.ask(graph, "Diamonds 怎么提现？")

    assert out["verdict"]["answerable"] is True
    assert out["gap"] is None
    assert "record" not in calls


def test_judge_unavailable_records_conservatively():
    """裁判不可用（返回 None）→ 保守地按哨兵结论记账，不丢真实缺口。"""
    graph, calls, _ = _build_phase2("in_scope_gap", judge_none=True)
    out = graphmod.ask(graph, "Diamonds 怎么提现？")

    assert out["verdict"] is None
    assert out["gap"] is not None
    assert "record" in calls
