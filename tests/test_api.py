"""FastAPI 层单测：用假 pipeline 替换真实加载，全程离线。"""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from liverag.api import create_app, decode_image_base64, hit_to_dict
from liverag.retrieve import Hit


class FakePipeline:
    corpus_size = 4

    def __init__(self):
        self.settings = SimpleNamespace(
            embedding_model="text-embedding-v4",
            llm_provider="deepseek",
            llm_model="deepseek-v4-flash",
        )

    def retrieve(self, query, *, mode="hybrid", top_k=None):
        return [
            Hit(
                chunk_id="faq::0000",
                text="Have 1,000 followers to go LIVE.",
                metadata={
                    "chunk_id": "faq::0000",
                    "title": "LIVE FAQ",
                    "heading": "Who can use LIVE",
                    "page_url": "https://example.test/faq",
                    "doc_id": "faq.md",
                },
                score=0.0163,
                rank_vector=1,
            )
        ]


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr("liverag.api.load_pipeline", lambda *a, **k: FakePipeline())
    app = create_app(SimpleNamespace())
    return TestClient(app)


def test_hit_to_dict_shape():
    h = Hit("faq::0000", "t", {"title": "T"}, score=0.5, rank_vector=1)
    d = hit_to_dict(h, 1)
    assert d["n"] == 1
    assert d["chunk_id"] == "faq::0000"
    assert d["channels"] == ["向量#1"]


def test_healthz_ok(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["corpus_size"] == 4
    assert body["settings"]["embedding_model"] == "text-embedding-v4"


def test_retrieve_endpoint(client):
    resp = client.post("/retrieve", json={"query": "followers"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["hits"][0]["chunk_id"] == "faq::0000"
    assert body["mode"] == "hybrid"


def test_retrieve_rejects_bad_k(client):
    resp = client.post("/retrieve", json={"query": "x", "k": 999})
    assert resp.status_code == 422


def test_retrieve_requires_query(client):
    resp = client.post("/retrieve", json={})
    assert resp.status_code == 422


def test_healthz_reports_no_index_when_load_fails(monkeypatch):
    from fastapi.testclient import TestClient

    def boom(*a, **k):
        raise FileNotFoundError("no index")

    monkeypatch.setattr("liverag.api.load_pipeline", boom)
    client = TestClient(create_app(SimpleNamespace()))
    body = client.get("/healthz").json()
    assert body["status"] == "no_index"


def test_answer_answered_has_no_gap_field(client, monkeypatch):
    from liverag import generate, gaps

    called = {"record": False}
    monkeypatch.setattr(gaps, "record_gap", lambda *a, **k: called.__setitem__("record", True))
    monkeypatch.setattr(
        generate,
        "answer_question",
        lambda q, hits, settings=None: generate.Answer(
            q, "You need 1,000 followers [1].", list(hits), [1], True, generate.STATUS_ANSWERED
        ),
    )

    body = client.post("/answer", json={"question": "How many followers?"}).json()
    assert body["status"] == "answered"
    assert body["citations"] == [1]
    assert "gap" not in body
    assert called["record"] is False


def test_answer_records_gap_for_in_scope_gap(client, monkeypatch):
    from liverag import generate, gaps
    from liverag.judge import AnswerabilityVerdict

    captured: dict = {}

    def fake_record_gap(question, **kw):
        captured["question"] = question
        captured.update(kw)
        return {"asked_at": "2026-01-01T00:00:00+00:00", "asked_count": 1}

    monkeypatch.setattr(gaps, "record_gap", fake_record_gap)
    # 裁判只在缺口态才跑：这里让它确认「资料确实不够」，于是正常记账。
    monkeypatch.setattr(
        "liverag.judge.build_answerability_judge",
        lambda settings: (lambda q, hits: AnswerabilityVerdict(answerable=False, missing=["兑换比例"])),
    )
    monkeypatch.setattr(
        generate,
        "answer_question",
        lambda q, hits, settings=None: generate.Answer(
            q, generate.FALLBACK_IN_SCOPE_GAP, list(hits), [], True, generate.STATUS_IN_SCOPE_GAP, "缺兑换比例"
        ),
    )

    body = client.post("/answer", json={"question": "Diamonds 怎么提现？"}).json()
    assert body["status"] == "in_scope_gap"
    assert body["gap"] == {"recorded": True, "asked_at": "2026-01-01T00:00:00+00:00", "asked_count": 1}
    assert body["gap_verdict"]["answerable"] is False
    assert captured["question"] == "Diamonds 怎么提现？"
    assert captured["reason"] == "缺兑换比例"
    assert captured["mode"] == "hybrid"


def test_answer_judge_contradiction_skips_gap_record(client, monkeypatch):
    """裁判判「其实答得上」→ 不写台账，并在响应里回报 gap_verdict。"""
    from liverag import generate, gaps
    from liverag.judge import AnswerabilityVerdict

    called = {"record": False}
    monkeypatch.setattr(gaps, "record_gap", lambda *a, **k: called.__setitem__("record", True))
    monkeypatch.setattr(
        "liverag.judge.build_answerability_judge",
        lambda settings: (lambda q, hits: AnswerabilityVerdict(answerable=True, reasoning="资料其实够")),
    )
    monkeypatch.setattr(
        generate,
        "answer_question",
        lambda q, hits, settings=None: generate.Answer(
            q, generate.FALLBACK_IN_SCOPE_GAP, list(hits), [], True, generate.STATUS_IN_SCOPE_GAP, "缺兑换比例"
        ),
    )

    body = client.post("/answer", json={"question": "Diamonds 怎么提现？"}).json()
    assert body["status"] == "in_scope_gap"
    assert "gap" not in body                       # 被裁判拦下，未记账
    assert body["gap_verdict"]["answerable"] is True
    assert called["record"] is False


def test_decode_image_base64_both_forms():
    raw = b"fake-image-bytes"
    plain = base64.b64encode(raw).decode("ascii")
    assert decode_image_base64(plain) == raw
    assert decode_image_base64(f"data:image/png;base64,{plain}") == raw


def test_answer_with_image_runs_vision_and_returns_insight(client, monkeypatch):
    """带 `image_base64` → 图跑 vision 节点、洞察作为第 1 条证据，并在响应里回报 image_insight。"""
    from liverag import generate, gaps
    from liverag.vision import FakeVision

    vision = FakeVision()
    monkeypatch.setattr("liverag.vision.build_vision", lambda settings: vision)
    monkeypatch.setattr(gaps, "record_gap", lambda *a, **k: {})
    captured: dict = {}

    def fake_answer(q, hits, settings=None):
        captured["hits"] = list(hits)
        return generate.Answer(q, "ok [1]", list(hits), [1], True, generate.STATUS_ANSWERED)

    monkeypatch.setattr(generate, "answer_question", fake_answer)

    img = base64.b64encode(b"fake-image-bytes").decode("ascii")
    body = client.post(
        "/answer",
        json={"question": "这张图说了什么？", "image_base64": img, "image_mime": "image/png"},
    ).json()

    assert body["status"] == "answered"
    assert body["image_insight"]["ocr_text"] == "TikTok LIVE rules"
    # 图片洞察被前置为第 1 条证据，供下游 [1] 引用
    assert captured["hits"][0].metadata["doc_kind"] == "image"
    # vision 确实被调用，且收到的是解码后的 bytes
    assert vision.calls and vision.calls[0][0] == "bytes"


def test_answer_without_image_is_pure_text(client, monkeypatch):
    """不带图片 → 不走 vision 节点、响应无 image_insight（纯文本链路零回归）。"""
    from liverag import generate, gaps

    monkeypatch.setattr(gaps, "record_gap", lambda *a, **k: {})
    monkeypatch.setattr(
        generate,
        "answer_question",
        lambda q, hits, settings=None: generate.Answer(
            q, "You need 1,000 followers [1].", list(hits), [1], True, generate.STATUS_ANSWERED
        ),
    )

    body = client.post("/answer", json={"question": "How many followers?"}).json()
    assert body["status"] == "answered"
    assert "image_insight" not in body


def test_answer_judge_failure_falls_back_to_recording(client, monkeypatch):
    """裁判不可用（构造即报错）→ 不 500，保守地按哨兵结论记账。"""
    from liverag import generate, gaps

    called = {"record": 0}
    monkeypatch.setattr(
        gaps,
        "record_gap",
        lambda *a, **k: called.__setitem__("record", called["record"] + 1) or {"asked_at": "T", "asked_count": 1},
    )

    def boom(settings):
        raise RuntimeError("no key / judge down")

    monkeypatch.setattr("liverag.judge.build_answerability_judge", boom)
    monkeypatch.setattr(
        generate,
        "answer_question",
        lambda q, hits, settings=None: generate.Answer(
            q, generate.FALLBACK_IN_SCOPE_GAP, list(hits), [], True, generate.STATUS_IN_SCOPE_GAP, "缺料"
        ),
    )

    body = client.post("/answer", json={"question": "Diamonds 怎么提现？"}).json()
    assert body["status"] == "in_scope_gap"
    assert body["gap"]["recorded"] is True
    assert "gap_verdict" not in body               # 裁判没给出结论
    assert called["record"] == 1
