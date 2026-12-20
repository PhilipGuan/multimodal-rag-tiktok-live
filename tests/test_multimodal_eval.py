"""多模态评测单测：**全程离线**（replay 洞察 + 桩检索器，0 网络、0 额度）。

覆盖三件事：
  1) 冻结评测集 `evals/golden_set_multimodal.json` 自身合法（字段齐、图片存在）；
  2) `replay_insight` 能把评测项里的参考答案复现成 `VisionInsight`；
  3) `evaluate_multimodal` 的指标口径正确（尤其是「检索增强增益 uplift」）。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from liverag.evalkit import (
    _expected_hit,
    evaluate_multimodal,
    load_golden,
    replay_insight,
    run_multimodal,
    summarize_multimodal,
)
from liverag.retrieve import Hit
from liverag.vision import FakeVision, VisionInsight

EVALS = Path(__file__).resolve().parent.parent / "evals"
GOLDEN_MM = EVALS / "golden_set_multimodal.json"

FOLLOWERS_TEXT = "To use LIVE on TikTok, you must: Have 1,000 followers to go LIVE (may vary across regions)."


def _hit(text: str, chunk_id: str = "faq::0000") -> Hit:
    return Hit(chunk_id, text, {"chunk_id": chunk_id, "title": "LIVE FAQ", "doc_id": "faq.md"}, score=1.0)


class _StubPipeline:
    """桩流水线：检索只认「followers」这个词，用于确定性地演示检索增强增益。"""

    def __init__(self):
        self.settings = SimpleNamespace(vl_model="fake-vl")
        self.calls: list[str] = []
        self._vision = FakeVision()

    def retrieve(self, query, *, mode="hybrid", top_k=None):
        self.calls.append(query)
        if "followers" in query.lower():
            return [_hit(FOLLOWERS_TEXT)]
        return [_hit("Totally unrelated passage about something else.", "other::0000")]

    def vision(self):
        return self._vision


def _items() -> list[dict]:
    return [
        {
            "id": "s1",
            "image": "images/x.png",
            "query": "图里的开播门槛是多少？",
            "lang": "zh",
            "category": "image_rule",
            "expected_terms": ["followers"],
            "expected_ocr": ["1,000 followers"],
            "evidence": ["Have 1,000 followers to go LIVE"],
            "replay_insight": {
                "summary": "开播门槛截图",
                "ocr_text": "Have 1,000 followers to go LIVE",
                "domain_hint": "TikTok LIVE 规则",
                "search_terms": ["followers"],
            },
        },
        {
            "id": "s2",
            "image": "images/y.png",
            "query": "How old?",
            "lang": "en",
            "category": "image_ocr",
            "evidence": ["18 years old"],
            "replay_insight": {
                "summary": "年龄要求截图",
                "ocr_text": "18 years old",
                "domain_hint": "规则",
                "search_terms": ["age"],
            },
        },
        {
            "id": "s3",
            "image": "images/z.png",
            "query": "再问一次门槛",
            "lang": "zh",
            "category": "image_rule",
            "evidence": ["Have 1,000 followers to go LIVE"],
            "replay_insight": {"summary": "无检索词的截图", "search_terms": []},
        },
        {
            "id": "s4",
            "image": "images/w.png",
            "query": "看图",
            "lang": "zh",
            "category": "image_ocr",
            "expected_terms": ["nonexistent-token"],
            "expected_ocr": ["never-in-ocr"],
            "evidence": ["nothing will match"],
            "replay_insight": {"summary": "期望值对不上的截图", "ocr_text": "abc", "search_terms": ["followers"]},
        },
    ]


# --------------------------------------------------------------------------- #
# 冻结评测集自检
# --------------------------------------------------------------------------- #
def test_golden_multimodal_is_wellformed():
    golden = json.loads(GOLDEN_MM.read_text(encoding="utf-8"))
    assert golden["meta"]["total"] == len(golden["items"])
    for item in golden["items"]:
        for key in ("id", "image", "query", "evidence", "replay_insight"):
            assert key in item, f"{item.get('id')} 缺字段 {key}"
        assert item["replay_insight"].get("search_terms"), f"{item['id']} 缺 replay_insight.search_terms"
        # 图片必须真实存在（live 模式要读它）
        assert (EVALS / item["image"]).is_file(), f"图片不存在：{item['image']}"


def test_load_golden_reads_items():
    golden = load_golden(GOLDEN_MM)
    assert len(golden["items"]) >= 6


# --------------------------------------------------------------------------- #
# replay_insight
# --------------------------------------------------------------------------- #
def test_replay_insight_maps_fields():
    item = {"replay_insight": {"summary": "s", "ocr_text": "o", "domain_hint": "d", "search_terms": ["a", "b"]}}
    ins = replay_insight(item)
    assert isinstance(ins, VisionInsight)
    assert (ins.summary, ins.ocr_text, ins.domain_hint) == ("s", "o", "d")
    assert ins.search_terms == ["a", "b"]
    assert ins.used_vlm is False


def test_replay_insight_none_without_data():
    assert replay_insight({}) is None


# --------------------------------------------------------------------------- #
# 指标口径
# --------------------------------------------------------------------------- #
def test_expected_hit_semantics():
    assert _expected_hit([], ["anything"]) is True          # 无期望 → 不扣分
    assert _expected_hit(["FOLLOWERS"], ["followers"]) is True
    assert _expected_hit(["nope"], ["followers"]) is False


def test_evaluate_multimodal_uplift_and_rates():
    pipe = _StubPipeline()
    entry = evaluate_multimodal(pipe, _items(), describe_fn=replay_insight, mode="hybrid", k=5, mrr_k=10)
    m = entry["metrics"]

    # 纯文本 0 命中；带图后 s1（检索词 = followers）被增强命中
    assert m["recall@5_text_only"] == 0.0
    assert m["recall@5_with_image"] == 0.25
    assert m["augmentation_uplift"] == 0.25
    assert m["lift_items"] == 1
    assert m["loss_items"] == 0
    assert m["structured_rate"] == 1.0
    assert m["term_hit_rate"] == 0.75          # s4 的期望词对不上
    assert m["ocr_hit_rate"] == 0.75           # s4 的期望 OCR 对不上
    assert m["items"] == 4

    rows = {r["id"]: r for r in entry["items"]}
    assert rows["s1"]["hit_with_image"] is True and rows["s1"]["hit_text_only"] is False
    assert rows["s1"]["augmented"] is True
    assert rows["s3"]["augmented"] is False    # 无检索词 → 查询未被改写
    assert rows["s2"]["hit_with_image"] is False
    assert rows["s4"]["term_hit"] is False and rows["s4"]["ocr_hit"] is False


def test_summarize_multimodal_empty():
    assert summarize_multimodal([], k=5, mrr_k=10) == {}


# --------------------------------------------------------------------------- #
# run_multimodal 端到端（replay 与 live 两条路径）
# --------------------------------------------------------------------------- #
def test_run_multimodal_replay_writes_report(tmp_path):
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps({"meta": {"version": "test"}, "items": _items()}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "report.json"

    report = run_multimodal(_StubPipeline(), golden, mode="hybrid", out_path=out, verbose=False)

    assert report["backend"].startswith("replay")
    assert report["golden_meta"] == {"version": "test"}
    assert report["metrics"]["lift_items"] == 1
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8"))["mode"] == "hybrid"


def test_run_multimodal_live_calls_vision_engine(tmp_path):
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps({"items": _items()[:1]}, ensure_ascii=False), encoding="utf-8")

    pipe = _StubPipeline()
    report = run_multimodal(pipe, golden, live=True, verbose=False)

    assert report["backend"].startswith("live")
    # 每张图都被 vision 引擎读一次
    assert len(pipe.vision().calls) == 1
