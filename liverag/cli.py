"""CLI：五个子命令（Q9）。

    python -m liverag ingest [--check]          建库（读语料 → 切块 → 嵌入 → 落盘）
    python -m liverag ask "问题" [--capture] [--image 图片路径]  提问（召回 + 生成；有图则先看图）
    python -m liverag serve [--port 8000]       起 FastAPI 服务
    python -m liverag eval [--judge]            跑评测矩阵，产指标报告
    python -m liverag eval --multimodal         跑图片理解评测（默认离线 replay；加 --image-live 用真 VLM）
    python -m liverag gaps [--review] [--json]  查看缺口待办 / 复核补料后能否作答

所有子命令都先打印一份「配置来源自检」，让你随时看清：
Key 从哪个文件第几行读到、站点是国际站还是中国站、参数取值是多少。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings, get_settings
from .evalkit import load_golden
from .gaps import ensure_gap_file, format_gaps_table, load_gaps, open_gaps, record_gap, review_gaps
from .pipeline import MODES, ingest, load_pipeline, read_index_meta

DEFAULT_GOLDEN = Path("evals/golden_set.json")
DEFAULT_REPORT = Path("evals/report.json")
DEFAULT_GOLDEN_MM = Path("evals/golden_set_multimodal.json")
DEFAULT_REPORT_MM = Path("evals/report_multimodal.json")
DEFAULT_GAPS = Path("evals/knowledge_gaps.jsonl")


def _settings(args) -> Settings:
    return get_settings(require_llm_key=not args.check)


def _print_settings(settings: Settings, *, check_only: bool) -> None:
    print("=" * 74)
    print("配置自检" + ("（--check：只读配置，不建库）" if check_only else ""))
    print("=" * 74)
    for line in settings.summary_lines():
        print("  " + line)
    print("=" * 74)


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #
def cmd_ingest(args) -> int:
    settings = _settings(args)
    _print_settings(settings, check_only=args.check)
    if args.check:
        return 0
    meta = ingest(settings)
    print("-" * 74)
    print(f"完成。切块 {meta['chunk_count']} 条 / 文件 {meta['doc_count']} 个。")
    return 0


# --------------------------------------------------------------------------- #
# ask
# --------------------------------------------------------------------------- #
def cmd_ask(args) -> int:
    from .generate import STATUS_IN_SCOPE_GAP

    settings = _settings(args)
    _print_settings(settings, check_only=False)
    pipeline = load_pipeline(settings)
    image = Path(args.image) if args.image else None
    result = pipeline.ask(
        args.question, mode=args.mode, top_k=args.top_k,
        image=image, image_mime=args.image_mime,
    )

    gap_rec = None
    if args.capture and result.status == STATUS_IN_SCOPE_GAP:
        gap_rec = record_gap(
            args.question,
            settings=settings,
            mode=args.mode,
            reason=result.gap_reason,
            hits=result.hits,
        )

    if args.json:
        payload = result.to_dict()
        if result.image_insight:
            payload["image_insight"] = result.image_insight
        if gap_rec is not None:
            payload["gap"] = {"recorded": True, "asked_at": gap_rec["asked_at"], "asked_count": gap_rec["asked_count"]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"\n问题：{args.question}    （检索模式：{args.mode}  状态：{result.status}）")
        print("-" * 74)
        if result.image_insight:
            print(f"图片洞察：{result.image_insight.get('summary', '')}")
            ocr = result.image_insight.get("ocr_text")
            if ocr:
                print(f"          图中文字：{ocr}")
        print(f"回答：\n{result.text}\n")
        if result.citations:
            print(f"引用编号：{result.citations}")
        if result.status == STATUS_IN_SCOPE_GAP:
            if gap_rec is not None:
                print(f"[缺口已记录] {settings.gaps_path}")
                print(f"             首次提出 {gap_rec['asked_at']}，累计 {gap_rec['asked_count']} 次")
            else:
                print("[提示] 该问题属于 Type-3 缺口；加 --capture 可写入缺口台账供维护者补料")
        print(f"召回片段（共 {len(result.hits)} 条）：")
        for i, hit in enumerate(result.hits, start=1):
            print(f"  {hit.cite_label(i)}")
            print(f"      来源：{hit.metadata.get('page_url') or hit.metadata.get('doc_id')}")
            print(f"      分数：{round(hit.score, 6)}   通道：{', '.join(hit.channels) or '—'}")
    if args.show_context:
        print("-" * 74)
        for i, hit in enumerate(result.hits, start=1):
            print(f"\n[{i}] {hit.chunk_id}\n{hit.text}")
    return 0


# --------------------------------------------------------------------------- #
# serve
# --------------------------------------------------------------------------- #
def cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app

    settings = _settings(args)
    _print_settings(settings, check_only=False)
    print(f"启动服务：http://{args.host}:{args.port}  （Ctrl-C 停止）")
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")
    return 0


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #
def _resolve_out(args, settings) -> Path | None:
    """决定评测报告写到哪里。

    · 显式给了 `--out` → 尊重它（相对路径按项目根解析）
    · 没给 `--out` 且带 `--limit`（冒烟跑）→ **返回 None，不写文件**，
      以免「快速冒烟」把正式报告 `evals/report.json` 覆盖成残缺版本
    · 没给 `--out` 且跑全量 → 写默认报告（多模态写 `evals/report_multimodal.json`）
    """
    if args.out:
        out = Path(args.out)
        return out if out.is_absolute() else settings.knowledge_dir.parent / out
    if args.limit:
        return None
    default = DEFAULT_REPORT_MM if args.multimodal else DEFAULT_REPORT
    return settings.knowledge_dir.parent / default


def _resolve_golden(args, settings) -> Path:
    """决定评测集：显式 `--golden` 优先；否则按是否多模态取默认冻结集。"""
    golden = Path(args.golden) if args.golden else (DEFAULT_GOLDEN_MM if args.multimodal else DEFAULT_GOLDEN)
    return golden if golden.is_absolute() else settings.knowledge_dir.parent / golden


def cmd_eval(args) -> int:
    settings = _settings(args)
    _print_settings(settings, check_only=False)

    golden = _resolve_golden(args, settings)
    if not golden.is_file():
        print(f"[错误] 评测集不存在：{golden}", file=sys.stderr)
        return 2

    pipeline = load_pipeline(settings)
    out = _resolve_out(args, settings)
    if out is None:
        print(f"[提示] 冒烟运行（--limit {args.limit}）：不写报告文件。"
              f"要落盘请显式 --out（正式报告默认写 {DEFAULT_REPORT_MM if args.multimodal else DEFAULT_REPORT}）")

    if args.multimodal:
        from .evalkit import run_multimodal

        run_multimodal(
            pipeline,
            golden,
            mode=(args.modes[0] if args.modes else "hybrid"),
            k=args.k,
            mrr_k=args.mrr_k,
            live=args.image_live,
            out_path=out,
        )
        return 0

    from .evalkit import run

    run(
        pipeline,
        golden,
        modes=args.modes or list(MODES),
        k=args.k,
        mrr_k=args.mrr_k,
        limit=args.limit,
        with_judge=args.judge,
        judge_limit=args.judge_limit,
        out_path=out,
    )
    return 0


# --------------------------------------------------------------------------- #
# gaps
# --------------------------------------------------------------------------- #
def _gaps_path(args, settings: Settings) -> Path:
    if not args.path:
        return settings.gaps_path
    out = Path(args.path)
    return out if out.is_absolute() else settings.knowledge_dir.parent / out


def cmd_gaps(args) -> int:
    settings = get_settings(require_llm_key=args.review)
    path = _gaps_path(args, settings)

    if args.ensure:
        ensure_gap_file(path)
        print(f"[已确保台账文件存在] {path}")

    records = load_gaps(path)
    pending = open_gaps(records)

    if not args.review:
        if args.json:
            print(json.dumps(
                {
                    "path": str(path),
                    "total": len(records),
                    "pending": len(pending),
                    "records": records,
                },
                ensure_ascii=False,
                indent=2,
            ))
            return 0
        print(f"缺口台账：{path}")
        print(f"总记录 {len(records)} 条 / 未闭环 {len(pending)} 条")
        print("-" * 74)
        print(format_gaps_table(records))
        print("-" * 74)
        print("提示：补料后运行 `python -m liverag gaps --review` 复核；"
              "脚本 / 管道读取请加 `--json`。")
        return 0

    _print_settings(settings, check_only=False)
    if not pending:
        print(f"台账 {path} 里没有未闭环缺口，无需复核。")
        return 0

    results = review_gaps(settings, path=path, top_k=args.top_k)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    print(f"复核完成：{len(results)} 条")
    print("-" * 74)
    for r in results:
        flag = "可完整回答" if r["answerable"] else "仍缺料"
        print(f"- [{flag}] {r['question']}")
        if r["missing"]:
            print(f"      仍缺：{'；'.join(r['missing'])}")
        if r["reasoning"]:
            print(f"      理由：{r['reasoning']}")
        if r["draft_answer"]:
            print(f"      草稿答案（供人工确认后回联提问者）：{r['draft_answer']}")
    answered = sum(1 for r in results if r["answerable"])
    print("-" * 74)
    print(f"其中 {answered} 条已可完整回答（记录已标记 resolved，可进入回联流程）。")
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m liverag",
        description="TikTok LIVE 知识库 RAG 实验台（教学型 demo）",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="建库：语料 → 切块 → 嵌入 → 落盘")
    p.add_argument("--check", action="store_true", help="只读配置并打印来源，不建库（无需 Key）")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="提问：召回 + 生成")
    p.add_argument("question", help="问题（中文或英文）")
    p.add_argument("--mode", choices=MODES, default="hybrid", help="检索模式，默认 hybrid")
    p.add_argument("--top-k", type=int, default=None, help="召回条数，默认取配置 RAG_FINAL_TOP_K")
    p.add_argument("--capture", action="store_true",
                   help="若判定为 Type-3 缺口（范围内但暂无资料），把问题写入缺口台账")
    p.add_argument("--image", default=None,
                   help="随问题附带的图片路径（可选）；给了就走「图片理解」链路，由 VLM 出洞察再作答")
    p.add_argument("--image-mime", default=None, help="图片 MIME（可选，缺省按扩展名 / PNG 推断）")
    p.add_argument("--show-context", action="store_true", help="打印召回片段全文")
    p.add_argument("--json", action="store_true", help="以 JSON 输出（便于管道处理）")
    p.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="启动 FastAPI 服务（POST /retrieve, POST /answer）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval", help="跑评测矩阵（文本 E1/E2/E3；加 --multimodal 跑图片理解评测）")
    p.add_argument("--golden", default=None,
                   help=f"冻结评测集路径（默认 {DEFAULT_GOLDEN}；--multimodal 时默认 {DEFAULT_GOLDEN_MM}）")
    p.add_argument("--multimodal", action="store_true",
                   help="跑多模态评测：图片洞察 → 检索增强 → 证据命中（默认离线 replay，只验证接线）")
    p.add_argument("--image-live", action="store_true",
                   help="多模态评测改用真实 VLM 读图（需要 Key；才评估识图质量）")
    p.add_argument("--out", default=None,
                   help=f"指标报告输出路径（默认 {DEFAULT_REPORT}；--multimodal 时默认 {DEFAULT_REPORT_MM}；"
                        f"带 --limit 冒烟时默认不写）")
    p.add_argument("--modes", nargs="+", choices=MODES, default=None,
                   help=f"要评测的系统，默认全部 {'/'.join(MODES)}（多模态只取第一个，缺省 hybrid）")
    p.add_argument("--k", type=int, default=5, help="recall@k 的 k")
    p.add_argument("--mrr-k", type=int, default=10, help="MRR@k 的 k")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    p.add_argument("--judge", action="store_true", help="启用 LLM 裁判（faithfulness / citation）")
    p.add_argument("--judge-limit", type=int, default=10, help="每套系统最多裁判多少条（0=全部）")
    p.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("gaps", help="缺口台账：查看待办（默认）或用裁判复核补料后能否作答（--review）")
    p.add_argument("--path", default=None,
                   help=f"台账文件路径（相对路径按项目根解析；默认取配置，即 {DEFAULT_GAPS}）")
    p.add_argument("--review", action="store_true",
                   help="对未闭环缺口重跑可答性裁判（需要 LLM Key），可答的标记 resolved 并生成草稿答案")
    p.add_argument("--top-k", type=int, default=None, help="复核时召回条数，默认取配置 RAG_FINAL_TOP_K")
    p.add_argument("--ensure", action="store_true", help="先确保台账文件存在（空白即可），再照常展示待办")
    p.add_argument("--json", action="store_true",
                   help="以 JSON 输出：默认视图输出台账结构 {path,total,pending,records}；--review 输出复核结果")
    p.set_defaults(func=cmd_gaps)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


# 便于在 notebook / 脚本里探查
__all__ = ["main", "build_parser", "load_golden", "read_index_meta", "load_pipeline"]
