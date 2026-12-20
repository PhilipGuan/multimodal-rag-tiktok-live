"""视觉层单测：编码、洞察解析、可插拔后端、与下游（检索/编排）的对接。全程离线（0 网络）。"""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

from liverag.retrieve import Hit
from liverag.vision import (
    DashScopeVision,
    FakeVision,
    VisionInsight,
    augment_query,
    build_vision,
    insight_to_hit,
    parse_insight,
    to_data_url,
)

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M8AAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


# --------------------------------------------------------------------------- #
# to_data_url
# --------------------------------------------------------------------------- #
def test_to_data_url_from_bytes_uses_explicit_mime():
    url = to_data_url(PNG_1PX, mime="image/png")
    assert url.startswith("data:image/png;base64,")
    assert base64.b64encode(PNG_1PX).decode("ascii") in url


def test_to_data_url_from_path_guesses_mime(tmp_path):
    p = tmp_path / "shot.png"
    p.write_bytes(PNG_1PX)
    url = to_data_url(str(p))
    assert url.startswith("data:image/png;base64,")


def test_to_data_url_defaults_to_png():
    assert to_data_url(b"abc").startswith("data:image/png;base64,")


# --------------------------------------------------------------------------- #
# parse_insight
# --------------------------------------------------------------------------- #
def test_parse_insight_reads_json_object():
    text = (
        '{"summary": "直播规则截图", "ocr_text": ">= 1000 followers", '
        '"domain_hint": "TikTok LIVE", "search_terms": ["followers", "LIVE"]}'
    )
    ins = parse_insight(text)
    assert ins.summary == "直播规则截图"
    assert ins.ocr_text == ">= 1000 followers"
    assert ins.domain_hint == "TikTok LIVE"
    assert ins.search_terms == ["followers", "LIVE"]
    assert ins.used_vlm is True


def test_parse_insight_tolerates_code_fence_and_prose():
    text = '好的，分析如下：\n```json\n{"summary": "图", "search_terms": ["a"]}\n```\n完毕'
    ins = parse_insight(text)
    assert ins.summary == "图"
    assert ins.search_terms == ["a"]


def test_parse_insight_accepts_search_terms_string():
    ins = parse_insight('{"summary": "x", "search_terms": "followers"}')
    assert ins.search_terms == ["followers"]


def test_parse_insight_falls_back_to_summary_on_garbage():
    ins = parse_insight("这不是 JSON")
    assert ins.summary == "这不是 JSON"
    assert ins.search_terms == []
    assert ins.used_vlm is True


def test_parse_insight_handles_empty():
    assert parse_insight("").summary == ""


# --------------------------------------------------------------------------- #
# VisionInsight
# --------------------------------------------------------------------------- #
def test_as_context_joins_present_fields():
    ins = VisionInsight(summary="图", ocr_text="文字", domain_hint="领域")
    assert "图片内容：图" in ins.as_context()
    assert "图中文字：文字" in ins.as_context()
    assert "所属领域：领域" in ins.as_context()


def test_as_context_handles_empty_insight():
    assert "未能从图片中提取到有效信息" in VisionInsight().as_context()


def test_to_dict_shape():
    d = VisionInsight(summary="a", ocr_text="b", domain_hint="c", search_terms=["x"], used_vlm=True).to_dict()
    assert set(d) == {"summary", "ocr_text", "domain_hint", "search_terms", "used_vlm"}


# --------------------------------------------------------------------------- #
# 后端构造
# --------------------------------------------------------------------------- #
def test_build_vision_fake_backend():
    engine = build_vision(SimpleNamespace(vision_backend="fake"))
    assert isinstance(engine, FakeVision)


def test_build_vision_unknown_backend_raises():
    with pytest.raises(ValueError):
        build_vision(SimpleNamespace(vision_backend="nope"))


def test_build_vision_dashscope_requires_key():
    settings = SimpleNamespace(
        vision_backend="dashscope",
        vl_model="qwen3-vl-plus",
        qwen_api_key="你的KEY",
        qwen_base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        require_dashscope_key=lambda: (_ for _ in ()).throw(SystemExit("no key")),
    )
    with pytest.raises(SystemExit):
        build_vision(settings)


def test_build_vision_dashscope_ok():
    settings = SimpleNamespace(
        vision_backend="dashscope",
        vl_model="qwen3-vl-plus",
        qwen_api_key="sk-real-key-0000",
        qwen_base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        require_dashscope_key=lambda: None,
    )
    engine = build_vision(settings)
    assert isinstance(engine, DashScopeVision)
    assert engine.model == "qwen3-vl-plus"


# --------------------------------------------------------------------------- #
# FakeVision
# --------------------------------------------------------------------------- #
def test_fake_vision_is_deterministic_and_records_calls():
    v = FakeVision()
    out = v.describe(b"img", mime="image/png", question="这图说什么？")
    assert isinstance(out, VisionInsight)
    assert out.summary
    assert v.calls == [("bytes", "image/png", "这图说什么？")]


# --------------------------------------------------------------------------- #
# DashScopeVision（注入假 LLM，离线验证多模态消息体）
# --------------------------------------------------------------------------- #
class _FakeChat:
    def __init__(self, content: str):
        self._content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self._content)


def test_dashscope_vision_sends_image_block_and_parses():
    fake = _FakeChat('{"summary": "截图", "ocr_text": "TikTok LIVE rules", "search_terms": ["LIVE"]}')
    engine = DashScopeVision(model="qwen3-vl-plus", api_key="k", base_url="u", llm=fake)
    ins = engine.describe(PNG_1PX, mime="image/png", question="规则是什么？")

    assert ins.summary == "截图"
    assert ins.search_terms == ["LIVE"]

    (message,) = fake.calls[0]
    blocks = message.content
    kinds = [b["type"] for b in blocks]
    assert kinds == ["text", "image_url"]
    assert blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "规则是什么？" in blocks[0]["text"]


# --------------------------------------------------------------------------- #
# 与下游对接
# --------------------------------------------------------------------------- #
def test_augment_query_noop_without_insight_or_terms():
    assert augment_query("问题", None) == "问题"
    assert augment_query("问题", VisionInsight(search_terms=[])) == "问题"


def test_augment_query_appends_search_terms():
    q = augment_query("这图说明了什么？", VisionInsight(search_terms=["followers", "LIVE"]))
    assert q.startswith("这图说明了什么？")
    assert "followers" in q and "LIVE" in q


def test_insight_to_hit_marks_doc_kind_image():
    hit = insight_to_hit(VisionInsight(summary="图", ocr_text="字"))
    assert isinstance(hit, Hit)
    assert hit.metadata["doc_kind"] == "image"
    assert hit.metadata["title"] == "用户附带图片"
    assert "图片内容：图" in hit.text


# --------------------------------------------------------------------------- #
# 编排对接：有图走 vision 节点 + 增强检索 + 图片作为 [1]；无图 = 纯文本原样
# --------------------------------------------------------------------------- #
class _DictAnswer:
    def __init__(self, status: str = "answered"):
        self._d = {"status": status, "text": "（答案）", "citations": [], "gap_reason": "", "hits": []}

    def to_dict(self) -> dict:
        return dict(self._d)


def _graph_with_vision(calls: dict, *, status: str = "answered"):
    from liverag import graph as graphmod

    hits = [Hit("faq::0000", "body", {"chunk_id": "faq::0000", "title": "FAQ", "heading": "H", "page_url": "u"})]

    def retrieve_fn(question, mode, top_k):
        calls["retrieve"] = (question, mode, top_k)
        return list(hits)

    def answer_fn(question, h):
        calls["answer"] = (question, h)
        return _DictAnswer(status)

    vision = FakeVision()

    def vision_fn(question, image, mime):
        return vision.describe(image, mime=mime, question=question)

    graph = graphmod.build_graph(
        SimpleNamespace(),
        retrieve_fn=retrieve_fn,
        answer_fn=answer_fn,
        record_fn=lambda *a, **k: {"status": "open", "asked_count": 1, "asked_at": "T"},
        vision_fn=vision_fn,
    )
    return graph, vision, hits


def test_graph_with_image_runs_vision_and_prepends_image_hit():
    from liverag import graph as graphmod

    calls: dict = {}
    graph, vision, hits = _graph_with_vision(calls)
    out = graphmod.ask(graph, "这图说明了什么？", image=PNG_1PX, image_mime="image/png")

    # ① vision 节点执行了，且拿到了问题
    assert vision.calls and vision.calls[0][2] == "这图说明了什么？"
    assert out["vision"]["summary"]
    # ② 检索查询被洞察的 search_terms 增强
    assert calls["retrieve"][0].startswith("这图说明了什么？")
    assert "followers" in calls["retrieve"][0]
    # ③ 图片洞察作为第一条证据前置，供下游 [1] 引用
    ans_hits = calls["answer"][1]
    assert ans_hits[0].metadata["doc_kind"] == "image"
    assert len(ans_hits) == len(hits) + 1


def test_graph_without_image_is_pure_text_zero_change():
    from liverag import graph as graphmod

    calls: dict = {}
    graph, vision, hits = _graph_with_vision(calls)
    out = graphmod.ask(graph, "多少粉丝能开播？")

    assert vision.calls == []                       # 未进 vision 节点
    assert out["vision"] is None
    assert calls["retrieve"] == ("多少粉丝能开播？", "hybrid", None)   # 查询未被改动
    assert calls["answer"][1] == hits               # 召回结果原样透传


def test_graph_image_gap_still_records(monkeypatch):
    from liverag import graph as graphmod

    calls: dict = {}
    graph, _, _ = _graph_with_vision(calls, status="in_scope_gap")
    out = graphmod.ask(graph, "这图说明了什么？", image=PNG_1PX)
    assert out["gap"] is not None
    assert out["gap"]["status"] == "open"
