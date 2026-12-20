"""缺口闭环（gap loop）：把「知识库应该有、但暂时没有」的问题（Type-3）接成一条可运转的链路。

三个环节，正好对应提问者对后端的三句承诺
-------------------------------------------------
    前端：「知识库暂时无法回答，待丰富后会主动联系你」
      ↓
    ① 落地（record_gap）   —— 把原文 + 提出时间写进 `evals/knowledge_gaps.jsonl`（append-only）。
                             文件随仓库交付，**初始为空白**；提问者信息字段先预留（asker=None）。
    ② 提醒（maintainer_digest）—— 把未闭环的缺口整理成人读清单，提示维护者补进 `knowledge/`。
    ③ 复核（review_gaps）  —— 补料后重跑「可答性裁判」：仅凭**当前**检索到的资料，能否完整回答？
                             判 true → 生成草稿答案、把记录标记为 resolved，供后续主动联系提问者。
                             （「联系」这一步是产品/运营动作，本项目只把材料准备好，属**预留**。）

为什么台账用 JSONL 而不是数据库：教学型 demo 不引入额外依赖；
一行一条 JSON，既能 `git diff` 看历史，也能被脚本顺序读。文件小，整体重写即可。

去重策略：同一条问题（归一化后）若已处于 open，则不再新增一行，
只把 `asked_count + 1`、刷新 `last_asked_at`——让维护者一眼看到「多少人卡在同一个坑里」。
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

GAP_STATUS_OPEN = "open"          # 待补料 / 待复核
GAP_STATUS_RESOLVED = "resolved"  # 已能完整回答（裁判判定通过）

ENCODING = "utf-8"


def now_iso() -> str:
    """统一的时间戳：带时区的 ISO 8601（到秒）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_question(text: str) -> str:
    """把问题归一化后用于去重：去首尾空白、压缩内部空白、忽略大小写。"""
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def gap_path_of(settings=None) -> Path:
    """决定缺口台账文件位置：优先取配置项 `RAG_GAPS_PATH`，缺失时回落到项目默认路径。"""
    path = getattr(settings, "gaps_path", None) if settings is not None else None
    if path:
        return Path(path)
    from .config import project_root

    return project_root() / "evals" / "knowledge_gaps.jsonl"


# --------------------------------------------------------------------------- #
# 记录模型
# --------------------------------------------------------------------------- #
@dataclass
class GapRecord:
    """一条缺口记录。字段顺序即文件里的可读顺序。"""

    question: str
    asked_at: str                          # 首次提出时间
    status: str = GAP_STATUS_OPEN
    mode: str = "hybrid"                   # 提问时用的检索模式
    reason: str = ""                       # 模型给出的「缺什么」一句话
    evidence: list[dict] = field(default_factory=list)  # 提问时召回到的弱证据（便于维护者定位）
    asker: dict | None = None              # 预留：提问者信息（发布后填充，如 {"user_id": ...}）
    asked_count: int = 1
    last_asked_at: str = ""
    resolved_at: str = ""
    draft_answer: str = ""                 # 复核通过后生成的草稿答案（供人工确认后回联）
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.last_asked_at:
            self.last_asked_at = self.asked_at

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "asked_at": self.asked_at,
            "status": self.status,
            "mode": self.mode,
            "reason": self.reason,
            "evidence": self.evidence,
            "asker": self.asker,
            "asked_count": self.asked_count,
            "last_asked_at": self.last_asked_at,
            "resolved_at": self.resolved_at,
            "draft_answer": self.draft_answer,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GapRecord":
        known = {f for f in cls.__dataclass_fields__}  # 容忍未来新增字段
        return cls(**{k: v for k, v in data.items() if k in known})


# --------------------------------------------------------------------------- #
# 读写
# --------------------------------------------------------------------------- #
def load_gaps(path: Path | None = None) -> list[dict]:
    """读取台账。文件不存在或为空 → 返回空列表（空白文件是合法的初始状态）。"""
    p = Path(path) if path is not None else gap_path_of()
    if not p.is_file():
        return []
    records: list[dict] = []
    for lineno, raw in enumerate(p.read_text(encoding=ENCODING).splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:  # 单行损坏不该让整条链路崩掉
            raise ValueError(f"缺口台账第 {lineno} 行不是合法 JSON：{exc}") from exc
    return records


def save_gaps(records: list[dict], path: Path | None = None) -> Path:
    """整体重写台账（一行一条 JSON，UTF-8、不转义中文）。"""
    p = Path(path) if path is not None else gap_path_of()
    p.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    p.write_text(body + ("\n" if body else ""), encoding=ENCODING)
    return p


def ensure_gap_file(path: Path | None = None) -> Path:
    """确保台账文件存在（空白即可）——「提前创建一个空白文件」的落地方式。"""
    p = Path(path) if path is not None else gap_path_of()
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file():
        p.touch()
    return p


# --------------------------------------------------------------------------- #
# ① 落地
# --------------------------------------------------------------------------- #
def record_gap(
    question: str,
    *,
    settings=None,
    path: Path | None = None,
    mode: str = "hybrid",
    reason: str = "",
    hits: list | None = None,
    asker: dict | None = None,
    now: str | None = None,
) -> dict:
    """记录一条 Type-3 缺口（幂等：同题在 open 时不重复建行，只累加次数）。

    返回被写入/更新后的那条记录（dict）。
    """
    p = Path(path) if path is not None else gap_path_of(settings)
    records = load_gaps(p)
    stamp = now or now_iso()
    target = normalize_question(question)

    evidence = [
        {
            "chunk_id": h.chunk_id,
            "title": h.metadata.get("title", ""),
            "heading": h.metadata.get("heading", ""),
            "page_url": h.metadata.get("page_url", ""),
            "score": round(h.score, 6),
        }
        for h in (hits or [])
    ]

    for rec in records:
        if rec.get("status") == GAP_STATUS_OPEN and normalize_question(rec.get("question", "")) == target:
            rec["asked_count"] = int(rec.get("asked_count", 1)) + 1
            rec["last_asked_at"] = stamp
            if reason and not rec.get("reason"):
                rec["reason"] = reason
            if asker and not rec.get("asker"):
                rec["asker"] = asker
            save_gaps(records, p)
            return rec

    rec = GapRecord(
        question=question.strip(),
        asked_at=stamp,
        mode=mode,
        reason=reason,
        evidence=evidence,
        asker=asker,
    ).to_dict()
    records.append(rec)
    save_gaps(records, p)
    return rec


# --------------------------------------------------------------------------- #
# ② 提醒维护者
# --------------------------------------------------------------------------- #
def open_gaps(records: list[dict]) -> list[dict]:
    """取出所有未闭环的缺口。"""
    return [r for r in records if r.get("status", GAP_STATUS_OPEN) == GAP_STATUS_OPEN]


def _display_width(text: str) -> int:
    """按终端显示宽度计算列数（CJK / 全角字符按 2 列，其余按 1 列）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def _fit_cell(text: str, width: int) -> str:
    """把单元格文本压平后按显示宽度截断（溢出以 … 收尾）并右侧补空格，使表格对齐。"""
    text = " ".join(str(text or "").split())  # 压平换行 / 连续空白，避免撑破表格
    if _display_width(text) <= width:
        return text + " " * (width - _display_width(text))
    kept = ""
    for ch in text:
        if _display_width(kept + ch) > width - 1:
            break
        kept += ch
    kept = kept.rstrip() + "…"
    return kept + " " * max(0, width - _display_width(kept))


def format_gaps_table(records: list[dict]) -> str:
    """把台账渲染成**人读对齐表格**（全角按 2 列），用于快速扫读全部缺口。

    与 `maintainer_digest`（逐条精读详情）互补：
      · 表格回答「有多少条 / 什么状态 / 卡了几次」——一眼看全貌；
      · digest 回答「具体缺什么、当时召回了哪些弱证据」——逐条定位。
    机器读取请改用记录本身（JSONL 或 CLI `gaps --json`），不要把本表格当数据源。
    """
    if not records:
        return "（台账为空：暂无记录）"

    columns = (("序号", 4), ("状态", 6), ("次数", 6), ("问题", 46), ("判定原因", 26))
    widths = [w for _, w in columns]

    def render(cells: list[str]) -> str:
        return "  ".join(_fit_cell(c, w) for c, w in zip(cells, widths)).rstrip()

    lines = [render([name for name, _ in columns]), "  ".join("-" * w for w in widths)]
    for i, rec in enumerate(records, start=1):
        status = "待补料" if rec.get("status", GAP_STATUS_OPEN) == GAP_STATUS_OPEN else "已闭环"
        lines.append(
            render([
                str(i),
                status,
                str(rec.get("asked_count", 1)),
                rec.get("question", ""),
                rec.get("reason", "") or "—",
            ])
        )
    return "\n".join(lines)


def maintainer_digest(records: list[dict], *, generated_at: str | None = None) -> str:
    """把未闭环缺口整理成一份给维护者看的 Markdown 待办清单。"""
    pending = open_gaps(records)
    stamp = generated_at or now_iso()
    lines = [
        "# 知识库缺口待办",
        "",
        f"生成时间：{stamp}",
        f"未闭环缺口：{len(pending)} 条（台账总记录 {len(records)} 条）",
        "",
    ]
    if not pending:
        lines.append("当前没有待补料的缺口。")
        return "\n".join(lines) + "\n"

    lines.append("> 处理方式：把对应内容补进 `knowledge/tiktok-live/`，重建索引后运行 `python -m liverag gaps --review` 复核。")
    lines.append("")
    for i, rec in enumerate(pending, start=1):
        lines.append(f"## {i}. {rec.get('question', '')}")
        lines.append(f"- 首次提出：{rec.get('asked_at', '')}")
        lines.append(f"- 最近提出：{rec.get('last_asked_at', '')}（累计 {rec.get('asked_count', 1)} 次）")
        if rec.get("reason"):
            lines.append(f"- 判定原因：{rec['reason']}")
        weak = rec.get("evidence") or []
        if weak:
            refs = "；".join(
                f"{(e.get('title') or e.get('doc_id') or '?')}"
                + (f" › {e['heading']}" if e.get("heading") else "")
                + f"（score={e.get('score')}）"
                for e in weak[:3]
            )
            lines.append(f"- 当时召回的弱相关片段（供定位，非答案）：{refs}")
        if rec.get("asker"):
            lines.append(f"- 提问者：{rec['asker']}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# ③ 裁判复核（补料后判定能否完整回答）
# --------------------------------------------------------------------------- #
def review_gaps(
    settings=None,
    *,
    path: Path | None = None,
    top_k: int | None = None,
    retrieve=None,
    judge=None,
    answer=None,
    persist: bool = True,
) -> list[dict]:
    """对每条未闭环缺口做「补料后重判」。

    依赖可注入（便于离线单测）：
      · retrieve(question) -> hits        默认走 `Pipeline.retrieve`
      · judge(question, hits) -> Verdict  默认走 `judge.build_answerability_judge`
      · answer(question, hits) -> str     默认走 `generate.answer_question`（仅在判定可答时才调用）

    返回逐条复核结果；`persist=True` 时把判定可答的记录标为 resolved 并写回台账。
    """
    p = Path(path) if path is not None else gap_path_of(settings)
    records = load_gaps(p)
    pending = open_gaps(records)
    if not pending:
        return []

    if retrieve is None:
        if settings is None:
            from .config import get_settings

            settings = get_settings()
        from .pipeline import load_pipeline

        pipe = load_pipeline(settings)
        retrieve = lambda q: pipe.retrieve(q, top_k=top_k)  # noqa: E731

    if judge is None:
        if settings is None:
            from .config import get_settings

            settings = get_settings()
        from .judge import build_answerability_judge

        judge = build_answerability_judge(settings)

    results: list[dict] = []
    for rec in pending:
        question = rec.get("question", "")
        hits = retrieve(question)
        verdict = judge(question, hits)
        verdict_dict = verdict.model_dump() if hasattr(verdict, "model_dump") else dict(verdict)

        draft = ""
        if verdict_dict.get("answerable"):
            if answer is None:
                from .generate import answer_question

                ans = answer_question(question, hits, settings=settings)
                draft = ans.text
            else:
                draft = answer(question, hits)
            rec["status"] = GAP_STATUS_RESOLVED
            rec["resolved_at"] = now_iso()
            rec["draft_answer"] = draft

        results.append(
            {
                "question": question,
                "asked_at": rec.get("asked_at", ""),
                "asked_count": rec.get("asked_count", 1),
                "answerable": bool(verdict_dict.get("answerable")),
                "missing": verdict_dict.get("missing", []),
                "reasoning": verdict_dict.get("reasoning", ""),
                "draft_answer": draft,
                "reviewed_at": now_iso(),
            }
        )

    if persist and any(r["answerable"] for r in results):
        save_gaps(records, p)
    return results
