"""CLI 参数与「评测报告写到哪」的解析（离线，不建库、不打网络）。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from liverag.cli import (
    DEFAULT_GOLDEN,
    DEFAULT_GOLDEN_MM,
    DEFAULT_REPORT,
    DEFAULT_REPORT_MM,
    _resolve_golden,
    _resolve_out,
    build_parser,
)


class _FakeSettings:
    knowledge_dir = Path("/tmp/proj/knowledge")


def _ns(**kw) -> Namespace:
    base = {"out": None, "limit": 0, "golden": None, "multimodal": False}
    base.update(kw)
    return Namespace(**base)


def test_eval_parser_out_default_is_none():
    args = build_parser().parse_args(["eval"])
    # 默认交给 _resolve_out 决定，以便按 --limit 分流（冒烟不落盘）
    assert args.out is None
    assert args.limit == 0


def test_full_eval_writes_default_report():
    out = _resolve_out(_ns(), _FakeSettings())
    assert out == _FakeSettings.knowledge_dir.parent / DEFAULT_REPORT
    assert out.name == "report.json"


def test_smoke_eval_does_not_write_report():
    # --limit 冒烟：默认不落盘，避免把正式报告覆盖成残缺版本
    assert _resolve_out(_ns(limit=5), _FakeSettings()) is None


def test_explicit_out_wins_even_with_limit():
    out = _resolve_out(_ns(out="evals/report_smoke.json", limit=5), _FakeSettings())
    assert out == _FakeSettings.knowledge_dir.parent / "evals/report_smoke.json"
    assert _resolve_out(_ns(out="/abs/x.json", limit=5), _FakeSettings()) == Path("/abs/x.json")


def test_multimodal_eval_writes_multimodal_report():
    out = _resolve_out(_ns(multimodal=True), _FakeSettings())
    assert out == _FakeSettings.knowledge_dir.parent / DEFAULT_REPORT_MM
    assert out.name == "report_multimodal.json"


def test_resolve_golden_switches_on_multimodal():
    root = _FakeSettings.knowledge_dir.parent
    assert _resolve_golden(_ns(), _FakeSettings()) == root / DEFAULT_GOLDEN
    assert _resolve_golden(_ns(multimodal=True), _FakeSettings()) == root / DEFAULT_GOLDEN_MM
    # 显式 --golden 永远优先
    assert _resolve_golden(_ns(golden="/abs/mm.json", multimodal=True), _FakeSettings()) == Path("/abs/mm.json")


def test_eval_parser_has_multimodal_flags():
    args = build_parser().parse_args(["eval", "--multimodal", "--image-live"])
    assert args.multimodal is True
    assert args.image_live is True
