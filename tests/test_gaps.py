"""缺口闭环单测：记录 / 去重 / 维护者清单 / 裁判复核（全程离线，0 网络）。"""

from __future__ import annotations

from types import SimpleNamespace

from liverag import gaps
from liverag.retrieve import Hit


def _hit(chunk_id: str = "faq::0000", text: str = "body") -> Hit:
    return Hit(
        chunk_id,
        text,
        {"chunk_id": chunk_id, "title": "LIVE FAQ", "heading": "Who can use LIVE", "page_url": "u"},
        score=0.1234567,
    )


class _Verdict:
    """假的 AnswerabilityVerdict（只需 model_dump）。"""

    def __init__(self, answerable: bool, missing=None, reasoning=""):
        self._d = {"answerable": answerable, "missing": missing or [], "reasoning": reasoning}

    def model_dump(self):
        return self._d


# --------------------------------------------------------------------------- #
def test_gap_path_prefers_settings_attribute(tmp_path):
    settings = SimpleNamespace(gaps_path=tmp_path / "g.jsonl")
    assert gaps.gap_path_of(settings) == tmp_path / "g.jsonl"


def test_gap_path_falls_back_to_project_default():
    path = gaps.gap_path_of(SimpleNamespace())
    assert path.name == "knowledge_gaps.jsonl"
    assert path.parent.name == "evals"


def test_ensure_gap_file_creates_blank(tmp_path):
    p = tmp_path / "nested" / "g.jsonl"
    gaps.ensure_gap_file(p)
    assert p.is_file()
    assert p.read_text(encoding="utf-8") == ""  # 「空白文件」：初始零字节


def test_shipped_blank_gap_file_exists():
    from liverag.config import project_root

    p = project_root() / "evals" / "knowledge_gaps.jsonl"
    assert p.is_file(), "仓库应预先交付空白缺口台账 evals/knowledge_gaps.jsonl"


def test_load_gaps_missing_file_is_empty(tmp_path):
    assert gaps.load_gaps(tmp_path / "nope.jsonl") == []


def test_normalize_question_collapses_and_lowercases():
    assert gaps.normalize_question("  Diamonds   怎么  提现？ ") == "diamonds 怎么 提现？"


# --------------------------------------------------------------------------- #
def test_record_gap_appends_with_expected_fields(tmp_path):
    p = tmp_path / "g.jsonl"
    rec = gaps.record_gap(
        "Diamonds 怎么提现？",
        path=p,
        mode="hybrid",
        reason="缺兑换比例",
        hits=[_hit()],
        now="2026-01-01T00:00:00+00:00",
    )
    assert rec["status"] == "open"
    assert rec["asked_at"] == "2026-01-01T00:00:00+00:00"
    assert rec["last_asked_at"] == "2026-01-01T00:00:00+00:00"
    assert rec["asked_count"] == 1
    assert rec["asker"] is None  # 提问者信息预留
    assert rec["reason"] == "缺兑换比例"
    assert rec["evidence"][0]["chunk_id"] == "faq::0000"
    assert len(gaps.load_gaps(p)) == 1


def test_record_gap_dedupes_same_question(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("Diamonds 怎么提现？", path=p, now="2026-01-01T00:00:00+00:00")
    rec = gaps.record_gap("  diamonds   怎么提现？ ", path=p, now="2026-01-02T00:00:00+00:00")
    assert rec["asked_count"] == 2
    assert rec["last_asked_at"] == "2026-01-02T00:00:00+00:00"
    assert rec["asked_at"] == "2026-01-01T00:00:00+00:00"  # 首次提出时间不变
    assert len(gaps.load_gaps(p)) == 1


def test_record_gap_keeps_distinct_questions(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("q1", path=p)
    gaps.record_gap("q2", path=p)
    assert len(gaps.load_gaps(p)) == 2


def test_load_gaps_rejects_corrupted_line(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('{"question": "ok"}\nnot-json\n', encoding="utf-8")
    import pytest

    with pytest.raises(ValueError):
        gaps.load_gaps(p)


# --------------------------------------------------------------------------- #
def test_open_gaps_filters_resolved(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("q1", path=p)
    gaps.record_gap("q2", path=p)
    recs = gaps.load_gaps(p)
    recs[0]["status"] = "resolved"
    gaps.save_gaps(recs, p)
    assert [r["question"] for r in gaps.open_gaps(gaps.load_gaps(p))] == ["q2"]


def test_maintainer_digest_lists_pending(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("Diamonds 怎么提现？", path=p, reason="缺兑换比例", hits=[_hit()])
    md = gaps.maintainer_digest(gaps.load_gaps(p))
    assert "Diamonds 怎么提现？" in md
    assert "缺兑换比例" in md
    assert "knowledge/" in md  # 提示维护者补进知识库
    assert "未闭环缺口：1 条" in md


def test_maintainer_digest_when_all_resolved(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("q", path=p)
    recs = gaps.load_gaps(p)
    recs[0]["status"] = "resolved"
    gaps.save_gaps(recs, p)
    assert "没有待补料的缺口" in gaps.maintainer_digest(gaps.load_gaps(p))


def test_format_gaps_table_empty():
    assert gaps.format_gaps_table([]) == "（台账为空：暂无记录）"


def test_format_gaps_table_renders_rows_and_truncates(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("Diamonds 怎么提现？", path=p, reason="缺兑换比例")
    long_q = "如何" + "很" * 60 + "长的问题"
    gaps.record_gap(long_q, path=p)
    table = gaps.format_gaps_table(gaps.load_gaps(p))
    lines = table.splitlines()
    assert lines[0].startswith("序号") and "问题" in lines[0]
    assert "Diamonds 怎么提现？" in table  # 短问题完整展示
    assert "缺兑换比例" in table
    assert "…" in table                     # 超长文本被截断
    assert len(lines) == 2 + 2              # 表头 + 分隔线 + 两行记录


# --------------------------------------------------------------------------- #
def test_review_gaps_marks_resolved_and_drafts_answer(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("Q-A", path=p)
    gaps.record_gap("Q-B", path=p)

    results = gaps.review_gaps(
        path=p,
        retrieve=lambda q: [_hit()],
        judge=lambda q, hits: _Verdict(q == "Q-A", missing=["还缺 R"], reasoning="部分可答"),
        answer=lambda q, hits: f"draft for {q} [1]",
    )
    by_q = {r["question"]: r for r in results}
    assert by_q["Q-A"]["answerable"] is True
    assert by_q["Q-A"]["draft_answer"] == "draft for Q-A [1]"
    assert by_q["Q-B"]["answerable"] is False
    assert by_q["Q-B"]["missing"] == ["还缺 R"]
    assert by_q["Q-B"]["draft_answer"] == ""

    recs = {r["question"]: r for r in gaps.load_gaps(p)}
    assert recs["Q-A"]["status"] == "resolved"
    assert recs["Q-A"]["resolved_at"]
    assert recs["Q-A"]["draft_answer"] == "draft for Q-A [1]"
    assert recs["Q-B"]["status"] == "open"


def test_review_gaps_returns_empty_when_nothing_pending(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.ensure_gap_file(p)
    assert gaps.review_gaps(path=p, retrieve=lambda q: [], judge=lambda q, h: _Verdict(False)) == []


def test_review_gaps_does_not_persist_when_all_unanswerable(tmp_path):
    p = tmp_path / "g.jsonl"
    gaps.record_gap("Q", path=p)
    gaps.review_gaps(path=p, retrieve=lambda q: [], judge=lambda q, h: _Verdict(False, missing=["X"]))
    assert gaps.load_gaps(p)[0]["status"] == "open"


# --------------------------------------------------------------------------- #
def test_config_exposes_gaps_path_default():
    from liverag.config import _RAG_DEFAULTS

    assert _RAG_DEFAULTS["RAG_GAPS_PATH"] == "evals/knowledge_gaps.jsonl"
