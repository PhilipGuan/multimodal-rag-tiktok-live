"""评测驱动：recall@k / MRR@10 + LLM 裁判（faithfulness / citation）。

评测的「相关性」怎么判定？（这是本项目最关键的一个设计取舍）
-------------------------------------------------
不按「文档级」判定，也不按「固定 chunk 序号」判定，而是 **证据片段（evidence）命中法**：
评测集里每条问题都带 1~2 段**从语料逐字复制**的短句（20~60 字符）。
一条召回的 chunk 只要**包含**这段证据，就算命中。

为什么这样设计：
  · **与切块参数解耦**：改 chunk_size 不会让评测集作废（文档级判定做不到 FAQ 的细粒度，
    而 chunk 序号级判定一改切块就全废）。
  · **可自动校验真伪**：证据串必须能在库里找到，否则说明评测集是编的——
    `evidence_coverage` 指标就是这个校验，正常应等于 100%。
  · **诚实记录局限**：证据串若恰好被切块边界劈成两半，会记成未命中（假阴性）。
    所以只用短串 + 100 字符重叠把概率压到很低，并在报告里如实标注。

指标口径：
  · recall@k   —— top-k 中有任意一条命中证据即为 1（k 默认 5）
  · MRR@10     —— 首个命中 chunk 名次的倒数（1/1、1/2…），top-10 内没有则 0
  · faithfulness —— 裁判判定答案是否被参考资料支持（只对生成链路抽样）
  · citation   —— 裁判判定引用编号是否有效且被支持
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Q14 判据：低于这两条线才考虑引入 rerank
RERANK_TRIGGER_RECALL = 0.85
RERANK_TRIGGER_MRR = 0.70


def _portable_path(path) -> str:
    """把报告里的路径记成**相对项目根**的写法。

    报告是随仓库交付的产物，若写入本机绝对路径就会泄露个人目录、且换机不可读；
    因此凡能相对化的路径一律相对化（不能则原样返回）。
    """
    from .config import project_root

    p = Path(path)
    try:
        return str(p.resolve().relative_to(project_root()))
    except ValueError:
        return str(p)


@dataclass
class ItemResult:
    id: str
    category: str
    lang: str
    query: str
    hit: bool
    first_rank: int | None
    top_hits: list = field(default_factory=list)
    answer: str = ""
    citations: list[int] = field(default_factory=list)
    faithful: bool | None = None
    citation_ok: bool | None = None
    notes: list[str] = field(default_factory=list)


def load_golden(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "items" not in data:
        raise ValueError(f"评测集格式不对，缺少 items 字段：{path}")
    return data


def evidence_hit(hits: list, evidence: list[str]) -> tuple[bool, int | None]:
    """在召回结果里找证据片段：返回 (是否命中, 首个命中的名次)。"""
    if not evidence:
        return False, None
    for rank, hit in enumerate(hits, start=1):
        text = hit.text
        if any(ev and ev in text for ev in evidence):
            return True, rank
    return False, None


def evidence_coverage(retriever, items: list[dict]) -> dict:
    """诊断指标：全部证据串在整库里能否找到（用于校验评测集本身没写错）。"""
    blob = "\n".join(retriever.texts)
    total = found = 0
    missing: list[str] = []
    for item in items:
        for ev in item.get("evidence", []):
            total += 1
            if ev and ev in blob:
                found += 1
            elif ev:
                missing.append(f"{item['id']}: {ev}")
    return {
        "total": total,
        "found": found,
        "coverage": round(found / total, 4) if total else 0.0,
        "missing": missing,
    }


def evaluate_system(
    pipeline,
    items: list[dict],
    *,
    mode: str = "hybrid",
    k: int = 5,
    mrr_k: int = 10,
    generate: bool = False,
    judge_faith=None,
    judge_cite=None,
    judge_limit: int = 0,
) -> dict:
    """跑一个系统（mode）的全部评测项，返回指标与逐条明细。"""
    from .generate import answer_question

    results: list[ItemResult] = []
    judged = 0

    for item in items:
        hits = pipeline.retrieve(item["query"], mode=mode, top_k=max(k, mrr_k))
        evidence = item.get("evidence", [])
        _, first_rank = evidence_hit(hits[:mrr_k], evidence)
        hit_in_topk = first_rank is not None and first_rank <= k
        result = ItemResult(
            id=item["id"],
            category=item.get("category", "?"),
            lang=item.get("lang", "?"),
            query=item["query"],
            hit=hit_in_topk,
            first_rank=first_rank,
            top_hits=[h.chunk_id for h in hits[:mrr_k]],
        )
        result.notes.append(f"recall@{k} 命中" if hit_in_topk else f"recall@{k} 未命中（首次命中名次 {first_rank}）")

        if generate and (judge_limit == 0 or judged < judge_limit):
            answer = answer_question(item["query"], hits[:k], settings=pipeline.settings)
            result.answer = answer.text
            result.citations = answer.citations
            if judge_faith is not None:
                try:
                    verdict = judge_faith(item["query"], answer.text, hits[:k])
                    result.faithful = bool(verdict.faithful)
                except Exception as exc:  # 裁判失败不应让整轮评测崩掉
                    result.notes.append(f"faithfulness 裁判异常: {type(exc).__name__}")
            if judge_cite is not None:
                try:
                    verdict = judge_cite(item["query"], answer.text, hits[:k])
                    result.citation_ok = bool(verdict.all_supported)
                except Exception as exc:
                    result.notes.append(f"citation 裁判异常: {type(exc).__name__}")
            judged += 1

        results.append(result)

    return {
        "mode": mode,
        "metrics": summarize(results, k=k, mrr_k=mrr_k),
        "by_category": summarize_by(results, "category", k=k),
        "by_lang": summarize_by(results, "lang", k=k),
        "results": results,
    }


def summarize(results: list[ItemResult], *, k: int, mrr_k: int) -> dict:
    n = len(results)
    if not n:
        return {}
    # recall@k：只统计「top-k 内命中」，与首次命中的名次无关，故重算一次
    recall_hits = sum(1 for r in results if r.first_rank is not None and r.first_rank <= k)
    mrr = sum((1.0 / r.first_rank) if r.first_rank else 0.0 for r in results) / n
    metrics = {
        f"recall@{k}": round(recall_hits / n, 4),
        f"MRR@{mrr_k}": round(mrr, 4),
        "items": n,
    }
    judged = [r for r in results if r.faithful is not None]
    if judged:
        metrics["faithfulness"] = round(sum(1 for r in judged if r.faithful) / len(judged), 4)
        metrics["faithfulness_judged"] = len(judged)
    cited = [r for r in results if r.citation_ok is not None]
    if cited:
        metrics["citation_ok"] = round(sum(1 for r in cited if r.citation_ok) / len(cited), 4)
        metrics["citation_judged"] = len(cited)
    return metrics


def summarize_by(results: list[ItemResult], key: str, *, k: int) -> dict:
    groups: dict[str, list[ItemResult]] = {}
    for r in results:
        groups.setdefault(getattr(r, key), []).append(r)
    out = {}
    for name, group in sorted(groups.items()):
        hits = sum(1 for r in group if r.first_rank is not None and r.first_rank <= k)
        out[name] = {
            "items": len(group),
            f"recall@{k}": round(hits / len(group), 4),
            f"MRR@{k}": round(sum((1.0 / r.first_rank) if r.first_rank else 0.0 for r in group) / len(group), 4),
        }
    return out


# --------------------------------------------------------------------------- #
# 多模态评测：图片洞察 → 检索增强 → 证据命中
# --------------------------------------------------------------------------- #
# 与文本评测同一判定法（evidence 命中），但多问两件事：
#   1) 图片洞察有没有结构化（VLM 出没出 summary / ocr_text / search_terms）；
#   2) 把图片洞察并入检索，相比「只用文字问题」有没有召回增益（augmentation_uplift）。
# 前者回答「看图这件事本身靠不靠谱」，后者回答「看图对最终问答到底有没有用」。
def _insight_field(insight, field: str) -> str:
    if insight is None:
        return ""
    if isinstance(insight, dict):
        return str(insight.get(field, "") or "")
    return str(getattr(insight, field, "") or "")


def _insight_terms(insight) -> list[str]:
    if insight is None:
        return []
    raw = insight.get("search_terms") if isinstance(insight, dict) else getattr(insight, "search_terms", None)
    return [str(t) for t in (raw or []) if str(t).strip()]


def _expected_hit(expected: list[str], pool: list[str]) -> bool:
    """期望串是否出现在 pool（大小写无关的子串命中，任一即可）；无期望则不扣分。"""
    if not expected:
        return True
    blob = " ".join(pool).lower()
    return any(str(e).lower() in blob for e in expected)


def replay_insight(item: dict):
    """离线后端：把评测项里的 `replay_insight` 复现成一个 `VisionInsight`（0 网络、0 额度）。

    与 `FakeEmbeddings` 同一取向——只验证「接线通不通」，**不评估识图质量**；
    识图质量要用真实 VLM（`live=True`）才谈得上。
    """
    from .vision import VisionInsight

    data = item.get("replay_insight")
    if not data:
        return None
    return VisionInsight(
        summary=data.get("summary", ""),
        ocr_text=data.get("ocr_text", ""),
        domain_hint=data.get("domain_hint", ""),
        search_terms=list(data.get("search_terms") or []),
        used_vlm=False,
    )


def evaluate_multimodal(
    pipeline,
    items: list[dict],
    *,
    describe_fn,
    mode: str = "hybrid",
    k: int = 5,
    mrr_k: int = 10,
) -> dict:
    """跑一个多模态评测集，返回指标与逐条明细。

    `describe_fn(item) -> VisionInsight`：产出图片洞察（离线用 `replay_insight`，live 用真实 VLM）。
    对每条问题同时算「纯文本召回」与「洞察增强后召回」，二者之差即图片洞察的检索增益。
    **不**把图片洞察本身当作证据参与判定——否则 ocr_text 里恰好抄到的原文会假装成「召回到的知识库片段」。
    """
    from .vision import augment_query

    rows: list[dict] = []
    for item in items:
        insight = describe_fn(item)
        text_hits = pipeline.retrieve(item["query"], mode=mode, top_k=max(k, mrr_k))
        aug_query = augment_query(item["query"], insight)
        aug_hits = (
            pipeline.retrieve(aug_query, mode=mode, top_k=max(k, mrr_k))
            if aug_query != item["query"]
            else text_hits
        )

        evidence = item.get("evidence", [])
        hit_text, rank_text = evidence_hit(text_hits[:mrr_k], evidence)
        hit_aug, rank_aug = evidence_hit(aug_hits[:mrr_k], evidence)

        terms = _insight_terms(insight)
        ocr_text = _insight_field(insight, "ocr_text")
        rows.append(
            {
                "id": item["id"],
                "image": item.get("image"),
                "query": item["query"],
                "lang": item.get("lang", "?"),
                "category": item.get("category", "?"),
                "augmented_query": aug_query,
                "augmented": aug_query != item["query"],
                "insight": insight.to_dict() if hasattr(insight, "to_dict") else insight,
                "hit_text_only": hit_text,
                "hit_with_image": hit_aug,
                "first_rank_text_only": rank_text,
                "first_rank_with_image": rank_aug,
                "structured": bool(terms or _insight_field(insight, "summary") or ocr_text),
                "term_hit": _expected_hit(item.get("expected_terms", []), terms),
                "ocr_hit": _expected_hit(item.get("expected_ocr", []), [ocr_text]),
            }
        )

    return {"metrics": summarize_multimodal(rows, k=k, mrr_k=mrr_k), "items": rows}


def summarize_multimodal(rows: list[dict], *, k: int, mrr_k: int) -> dict:
    n = len(rows)
    if not n:
        return {}

    def rate(key: str) -> float:
        return round(sum(1 for r in rows if r[key]) / n, 4)

    recall_text = rate("hit_text_only")
    recall_image = rate("hit_with_image")
    lift = [r for r in rows if r["hit_with_image"] and not r["hit_text_only"]]
    loss = [r for r in rows if r["hit_text_only"] and not r["hit_with_image"]]
    return {
        f"recall@{k}_text_only": recall_text,
        f"recall@{k}_with_image": recall_image,
        "augmentation_uplift": round(recall_image - recall_text, 4),
        "lift_items": len(lift),
        "loss_items": len(loss),
        "structured_rate": rate("structured"),
        "term_hit_rate": rate("term_hit"),
        "ocr_hit_rate": rate("ocr_hit"),
        "items": n,
    }


def run_multimodal(
    pipeline,
    golden_path: Path,
    *,
    mode: str = "hybrid",
    k: int = 5,
    mrr_k: int = 10,
    live: bool = False,
    out_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    """跑多模态评测集并汇总成一份报告。

    · `live=False`（默认）：用 `replay_insight` 复现 VLM 输出，**离线、可重复**，只验证接线；
    · `live=True`：用真实 VLM（`pipeline.vision()`）对 `evals/images/` 里的图跑一遍，才评估识图质量。
    """
    golden = load_golden(golden_path)
    items = golden["items"]
    images_root = Path(golden_path).resolve().parent

    if live:
        engine = pipeline.vision()

        def describe_fn(item):  # noqa: E306 —— live：读图，真调 VLM
            return engine.describe(images_root / item["image"], question=item["query"])

        backend = f"live(vlm)  model={getattr(pipeline.settings, 'vl_model', '?')}"
    else:
        describe_fn = replay_insight
        backend = "replay(离线：用 replay_insight 复现 VLM 输出，仅验证接线)"

    entry = evaluate_multimodal(pipeline, items, describe_fn=describe_fn, mode=mode, k=k, mrr_k=mrr_k)
    report: dict = {
        "generated_at": _now(),
        "golden_set": _portable_path(golden_path),
        "golden_meta": golden.get("meta", {}),
        "backend": backend,
        "mode": mode,
        **entry,
    }
    if verbose:
        _print_multimodal(report, k=k, mrr_k=mrr_k)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print(f"报告已写入: {out_path}")
    return report


def _print_multimodal(report: dict, *, k: int, mrr_k: int) -> None:
    m = report["metrics"]
    print(f"\n=== 多模态系统（{report['mode']}）· 后端 {report['backend']} ===")
    print(f"  recall@{k}  纯文本={m.get(f'recall@{k}_text_only')}  "
          f"带图={m.get(f'recall@{k}_with_image')}  "
          f"增益={m.get('augmentation_uplift')}"
          f"（命中 {m.get('lift_items')} / 丢失 {m.get('loss_items')}）")
    print(f"  洞察结构化率={m.get('structured_rate')}  "
          f"检索词命中率={m.get('term_hit_rate')}  OCR 命中率={m.get('ocr_hit_rate')}"
          f"  (n={m.get('items')})")
    for row in report["items"]:
        if row["hit_with_image"] and not row["hit_text_only"]:
            tag = "增强命中"
        elif row["hit_text_only"]:
            tag = "纯文本已中"
        else:
            tag = "未命中"
        print(f"    · {'✔' if row['hit_with_image'] else '✘'} {row['id']:4s} [{tag}] {row['query']}")


def rerank_should_trigger(report: dict, mode: str = "hybrid") -> tuple[bool, str]:
    """Q14 的明示判据：写死在这里，避免「感觉不好就加 rerank」。"""
    for entry in report.get("systems", []):
        if entry["mode"] == mode:
            metrics = entry["metrics"]
            recall = metrics.get("recall@5", 0.0)
            mrr = metrics.get("MRR@10", 0.0)
            triggered = recall < RERANK_TRIGGER_RECALL or mrr < RERANK_TRIGGER_MRR
            why = (
                f"recall@5={recall}（<{RERANK_TRIGGER_RECALL} 触发） / "
                f"MRR@10={mrr}（<{RERANK_TRIGGER_MRR} 触发）"
            )
            return triggered, why
    return False, "未找到该系统的指标"


def run(
    pipeline,
    golden_path: Path,
    *,
    modes: list[str],
    k: int = 5,
    mrr_k: int = 10,
    limit: int = 0,
    with_judge: bool = False,
    judge_limit: int = 10,
    out_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    """跑多套系统并汇总成一份报告（可直接落盘为 JSON，供 EVALUATION.md 引用）。"""
    golden = load_golden(golden_path)
    items = golden["items"][: limit or None]

    coverage = evidence_coverage(pipeline.retriever, golden["items"])

    judge_faith = judge_cite = None
    if with_judge:
        from .judge import build_judges

        judge_faith, judge_cite = build_judges(pipeline.settings)

    report: dict = {
        "generated_at": _now(),
        "golden_set": _portable_path(golden_path),
        "golden_meta": golden.get("meta", {}),
        "items_used": len(items),
        "evidence_coverage": coverage,
        "systems": [],
    }

    for mode in modes:
        entry = evaluate_system(
            pipeline,
            items,
            mode=mode,
            k=k,
            mrr_k=mrr_k,
            generate=with_judge,
            judge_faith=judge_faith,
            judge_cite=judge_cite,
            judge_limit=judge_limit,
        )
        entry_public = {
            "mode": mode,
            "metrics": entry["metrics"],
            "by_category": entry["by_category"],
            "by_lang": entry["by_lang"],
            "items": [
                {
                    "id": r.id,
                    "category": r.category,
                    "lang": r.lang,
                    "query": r.query,
                    "hit_in_topk": r.first_rank is not None and r.first_rank <= k,
                    "first_rank": r.first_rank,
                    "faithful": r.faithful,
                    "citation_ok": r.citation_ok,
                    "answer": r.answer,
                    "notes": r.notes,
                }
                for r in entry["results"]
            ],
        }
        report["systems"].append(entry_public)
        if verbose:
            _print_system(entry_public, k=k, mrr_k=mrr_k)

    triggered, why = rerank_should_trigger(report, mode="hybrid")
    report["rerank_decision"] = {
        "triggered": triggered,
        "criterion": f"recall@5 < {RERANK_TRIGGER_RECALL} 或 MRR@10 < {RERANK_TRIGGER_MRR}",
        "detail": why,
        "decision": "建议实施 E4（DashScope qwen3-rerank，纯 API 零下载）" if triggered else "不实施 E4：基已达线",
    }

    if verbose:
        print(f"\n证据覆盖率（评测集自检）: {coverage['found']}/{coverage['total']}"
              f" = {coverage['coverage'] * 100:.1f}%")
        if coverage["missing"]:
            for line in coverage["missing"][:10]:
                print(f"  ⚠️ 证据串在库里找不到：{line}")
        print(f"Rerank 判据: {triggered} —— {why}")
        print(f"结论: {report['rerank_decision']['decision']}")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print(f"报告已写入: {out_path}")
    return report


def _print_system(entry: dict, *, k: int, mrr_k: int) -> None:
    m = entry["metrics"]
    print(f"\n=== 系统 {entry['mode']} ===")
    print(f"  recall@{k} = {m.get(f'recall@{k}')}   MRR@{mrr_k} = {m.get(f'MRR@{mrr_k}')}"
          f"   (n={m.get('items')})")
    if "faithfulness" in m:
        print(f"  faithfulness = {m['faithfulness']}（裁判 {m.get('faithfulness_judged')} 条）"
              f"   citation_ok = {m.get('citation_ok')}")
    for name, sub in entry["by_category"].items():
        print(f"    · {name:14s} n={sub['items']:2d}  recall@{k}={sub[f'recall@{k}']}"
              f"  MRR@{k}={sub[f'MRR@{k}']}")
    for name, sub in entry["by_lang"].items():
        print(f"    · lang={name:4s} n={sub['items']:2d}  recall@{k}={sub[f'recall@{k}']}"
              f"  MRR@{k}={sub[f'MRR@{k}']}")


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")
