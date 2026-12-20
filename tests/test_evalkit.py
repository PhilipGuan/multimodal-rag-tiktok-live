"""评测层单测：证据命中、指标汇总、rerank 判据。"""

from __future__ import annotations

from liverag.evalkit import (
    RERANK_TRIGGER_MRR,
    RERANK_TRIGGER_RECALL,
    ItemResult,
    evidence_coverage,
    evidence_hit,
    rerank_should_trigger,
    summarize,
    summarize_by,
)
from liverag.retrieve import Hit


def _hit(chunk_id: str, text: str) -> Hit:
    return Hit(chunk_id=chunk_id, text=text, metadata={"chunk_id": chunk_id})


# --------------------------------------------------------------------------- #
def test_evidence_hit_finds_first_matching_rank():
    hits = [_hit("a", "nothing here"), _hit("b", "Have 1,000 followers to go LIVE")]
    ok, rank = evidence_hit(hits, ["Have 1,000 followers"])
    assert ok is True
    assert rank == 2


def test_evidence_hit_returns_false_when_absent():
    hits = [_hit("a", "nothing")]
    assert evidence_hit(hits, ["missing string"]) == (False, None)


def test_evidence_hit_with_no_evidence_is_miss():
    assert evidence_hit([_hit("a", "x")], []) == (False, None)


# --------------------------------------------------------------------------- #
def test_evidence_coverage_reports_missing():
    class FakeRetriever:
        texts = ["alpha beta", "gamma delta"]

    items = [
        {"id": "q1", "evidence": ["alpha"]},
        {"id": "q2", "evidence": ["gamma", "nope"]},
    ]
    cov = evidence_coverage(FakeRetriever(), items)
    assert cov["total"] == 3
    assert cov["found"] == 2
    assert cov["coverage"] == round(2 / 3, 4)
    assert cov["missing"] == ["q2: nope"]


# --------------------------------------------------------------------------- #
def test_summarize_recall_and_mrr():
    results = [
        ItemResult("q1", "faq_fact", "en", "a", True, 1),
        ItemResult("q2", "faq_fact", "en", "b", True, 2),
        ItemResult("q3", "policy_rule", "zh", "c", False, None),
    ]
    m = summarize(results, k=5, mrr_k=10)
    assert m["items"] == 3
    assert m["recall@5"] == round(2 / 3, 4)
    assert m["MRR@10"] == round((1 + 0.5 + 0) / 3, 4)


def test_summarize_counts_recall_only_within_k():
    results = [
        ItemResult("q1", "x", "en", "a", False, 8),  # 首次命中在第 8 名
    ]
    assert summarize(results, k=5, mrr_k=10)["recall@5"] == 0.0
    assert summarize(results, k=10, mrr_k=10)["recall@10"] == 1.0


def test_summarize_includes_judge_metrics_only_when_present():
    plain = summarize([ItemResult("q1", "x", "en", "a", True, 1)], k=5, mrr_k=10)
    assert "faithfulness" not in plain

    judged = ItemResult("q1", "x", "en", "a", True, 1, faithful=True, citation_ok=False)
    m = summarize([judged], k=5, mrr_k=10)
    assert m["faithfulness"] == 1.0
    assert m["citation_ok"] == 0.0


def test_summarize_by_groups_and_sorts():
    results = [
        ItemResult("q1", "faq_fact", "en", "a", True, 1),
        ItemResult("q2", "faq_fact", "en", "b", False, None),
        ItemResult("q3", "policy_rule", "zh", "c", True, 1),
    ]
    by = summarize_by(results, "category", k=5)
    assert set(by) == {"faq_fact", "policy_rule"}
    assert by["faq_fact"]["items"] == 2
    assert by["faq_fact"]["recall@5"] == 0.5
    assert by["policy_rule"]["recall@5"] == 1.0


def test_summarize_empty_returns_empty():
    assert summarize([], k=5, mrr_k=10) == {}


# --------------------------------------------------------------------------- #
def test_rerank_trigger_false_when_above_thresholds():
    report = {"systems": [{"mode": "hybrid", "metrics": {"recall@5": RERANK_TRIGGER_RECALL, "MRR@10": RERANK_TRIGGER_MRR}}]}
    triggered, _ = rerank_should_trigger(report, mode="hybrid")
    assert triggered is False


def test_rerank_trigger_true_when_below_recall():
    report = {"systems": [{"mode": "hybrid", "metrics": {"recall@5": 0.5, "MRR@10": 0.9}}]}
    triggered, why = rerank_should_trigger(report, mode="hybrid")
    assert triggered is True
    assert "recall@5" in why


def test_rerank_trigger_missing_mode():
    triggered, why = rerank_should_trigger({"systems": []}, mode="hybrid")
    assert triggered is False
    assert "未找到" in why
