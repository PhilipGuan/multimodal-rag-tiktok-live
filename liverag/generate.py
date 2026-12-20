"""生成层：把召回片段拼成带编号的上下文，让 LLM「只依据上下文 + 带引用」作答。

三条业务约束（多语言场景尤其重要）
-------------------------------------------------
1. **只依据上下文**：不允许用模型自身记忆补充事实，否则 faithfulness 评测毫无意义。
2. **必须带引用 `[n]`**：`[n]` 对应上下文里的第 n 条片段，这是 `citation 正确率` 的被测对象。
3. **用提问的语言回答**：中文提问就用中文答、英文提问就用英文答。
   语料本身全是英文，所以「中文问 → 英文证据 → 中文答」是本项目的核心演示。

无答案哨兵协议（本项目对「答不上来」的显式建模）
-------------------------------------------------
「答不上来」其实有两种截然不同的情况，前端话术与后端动作完全不同，必须分开：

  · **超出范围（out_of_scope）**：问题压根不属于本知识库的领域（如问天气、问做饭）。
    → 前端如实说明「不在覆盖范围内」，不记录、不回联。
  · **范围内缺口（in_scope_gap）**：问题属于 TikTok LIVE 范畴，但现有语料里没有对应内容。
    → 前端承诺「待知识库丰富后主动联系答复」；后端写入缺口台账（见 `liverag/gaps.py`），
      提醒维护者补料，补料后再用裁判复核能否作答。

怎么让模型表达「答不上来」？用一段**可解析的哨兵回执**代替自由发挥：

    [[NO_ANSWER]]
    SCOPE: out_of_scope        # 或 in_scope
    REASON: <一句话说明缺什么信息>

模型若正常作答，则完全不出现 `[[NO_ANSWER]]`。这样「答没答上来」就成了一段可判定的文本协议，
而不是靠事后猜测——这是让它可被单测、可被后端编排的前提。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")

# —— 无答案哨兵回执的解析规则 ——
NO_ANSWER_SENTINEL = "[[NO_ANSWER]]"
_SCOPE_RE = re.compile(r"SCOPE\s*[:：]\s*([A-Za-z_]+)")
_REASON_RE = re.compile(r"REASON\s*[:：]\s*(.+)")

# 四种结果的 status（见 `Answer.status`）
STATUS_ANSWERED = "answered"          # 正常作答
STATUS_OUT_OF_SCOPE = "out_of_scope"  # 超出知识库范围（Type-2）
STATUS_IN_SCOPE_GAP = "in_scope_gap"  # 范围内但暂无资料（Type-3，需记缺口）
STATUS_NO_EVIDENCE = "no_evidence"    # 一条都没召回（索引异常），无法判断

# —— 三档兜底话术（对提问者可见的文案）——
FALLBACK_OUT_OF_SCOPE = (
    "这个问题超出了本知识库的覆盖范围（本知识库只覆盖 TikTok LIVE 帮助中心的官方内容），"
    "因此我无法作答。你可以换一个与 TikTok LIVE 相关的问题。"
)
FALLBACK_IN_SCOPE_GAP = (
    "知识库暂时无法回答这个问题：它属于 TikTok LIVE 的范畴，但现有资料中还没有对应内容。"
    "我们已记录你的问题并提醒维护者补充资料，待知识库丰富后会主动联系你答复。"
)
FALLBACK_NO_EVIDENCE = "知识库中未找到相关依据，无法回答该问题。"

SYSTEM_PROMPT = """你是一个严谨的客服知识助手，服务于 TikTok LIVE 帮助中心。

回答纪律（必须逐条遵守）：
1. 只允许使用「参考资料」里出现的事实。**不得**使用你自己的记忆或常识补充任何内容。
2. 每一句包含事实的陈述，都要在句末标注来源编号，形如 [1] 或 [2][3]。
3. 用**提问所使用的语言**作答：提问是中文就用中文回答，提问是英文就用英文回答。
4. 简洁作答，先给结论，再给必要细节；不要复述参考资料原文，也不要输出编号之外的格式。

当「参考资料」不足以回答问题时
-------------------------------------------------
**禁止猜测、禁止编造条款、数字或日期。** 请只输出下面这种「无答案回执」，不要输出任何其他文字：

[[NO_ANSWER]]
SCOPE: out_of_scope
REASON: <一句话说明缺什么信息>

其中 SCOPE 只能取以下两个值之一：
- out_of_scope：问题根本不属于 TikTok LIVE 帮助中心的范畴（例如问天气、写代码、做饭）。
- in_scope：问题属于 TikTok LIVE 的范畴，但参考资料里没有能回答它的事实。
"""

# 仅当上下文里出现「用户附带图片」这条证据时，**追加**到系统提示词末尾（纯文本路径不追加，零回归）。
IMAGE_NOTE = (
    "补充：本次「参考资料」里包含一条「用户附带图片」，它是用户随问题一起提供的依据。"
    "该图片的内容同样是可用依据，可以像引用其他资料一样在句末标注编号；"
    "仍然不得使用参考资料以外的知识。"
)


def build_context_block(hits: list) -> str:
    """把召回结果拼成带编号的参考资料块。"""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        meta = hit.metadata
        source = meta.get("page_url") or meta.get("doc_id", "?")
        title = meta.get("title", "?")
        heading = meta.get("heading") or ""
        head = f"[{i}] 标题：{title}" + (f" › {heading}" if heading else "") + f"\n    来源：{source}"
        blocks.append(f"{head}\n    正文：{hit.text.strip()}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, hits: list) -> str:
    return (
        f"参考资料：\n\n{build_context_block(hits)}\n\n"
        f"---\n用户问题：{question}\n\n请按回答纪律作答。"
    )


@dataclass
class Answer:
    question: str
    text: str
    hits: list = field(default_factory=list)
    citations: list[int] = field(default_factory=list)
    used_llm: bool = False
    status: str = STATUS_ANSWERED
    gap_reason: str = ""
    # 有图时的图片洞察（结构化 dict）。**刻意不进 `to_dict()`**：它是链路元信息，不是答案内容，
    # 供 CLI / 调试展示「图片被看成了什么」，不改变对外响应契约。
    image_insight: dict | None = None

    @property
    def is_gap(self) -> bool:
        """是否需要写入缺口台账（Type-3）。"""
        return self.status == STATUS_IN_SCOPE_GAP

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "status": self.status,
            "citations": self.citations,
            "used_llm": self.used_llm,
            "gap_reason": self.gap_reason,
            "contexts": [
                {
                    "n": i,
                    "chunk_id": h.chunk_id,
                    "title": h.metadata.get("title", ""),
                    "heading": h.metadata.get("heading", ""),
                    "page_url": h.metadata.get("page_url", ""),
                    "doc_id": h.metadata.get("doc_id", ""),
                    "score": round(h.score, 6),
                    "channels": h.channels,
                }
                for i, h in enumerate(self.hits, start=1)
            ],
        }


def extract_citations(text: str) -> list[int]:
    """从答案里抽出被引用过的编号（去重、保序）。"""
    seen: list[int] = []
    for m in _CITATION_RE.finditer(text or ""):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def parse_no_answer(text: str) -> dict | None:
    """解析「无答案哨兵回执」。

    · 返回 None —— 模型正常作答了（文本里没有哨兵）；
    · 返回 {"scope": "out_of_scope"|"in_scope", "reason": str} —— 模型答不上来。

    兜底取向：哨兵出现、但 SCOPE 缺失或无法识别时，**默认按 in_scope 处理**——
    宁可多记一条缺口（不遗漏），也不要因为解析失败而把真实缺口当成"超范围"丢掉。
    """
    if not text or NO_ANSWER_SENTINEL not in text:
        return None
    scope = "in_scope"
    m = _SCOPE_RE.search(text)
    if m and m.group(1).strip().lower().startswith("out"):
        scope = "out_of_scope"
    reason = ""
    r = _REASON_RE.search(text)
    if r:
        reason = r.group(1).strip()
    return {"scope": scope, "reason": reason}


def build_llm(settings):
    """按 `LLM_PROVIDER` 构造对话模型；显式传参，绝不读 `OPENAI_*`，避免污染其他调用。"""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
    )


def answer_question(question: str, hits: list, llm=None, *, settings=None, image_insight: dict | None = None) -> Answer:
    """给定召回结果，生成带引用的答案。

    四种结果（见 `Answer.status`）：
      · answered      —— 正常作答，`text` 是答案本身；
      · out_of_scope  —— 超出知识库范围（Type-2），`text` 是"不在覆盖范围内"的兜底话术；
      · in_scope_gap  —— 范围内暂无资料（Type-3），`text` 是"待丰富后主动联系"的兜底话术；
      · no_evidence   —— 一条都没召回（索引异常），无法判断属于上面哪一种。

    `image_insight` 仅用于把「图片洞察」挂到返回的 `Answer` 上供展示（可选，不影响作答逻辑）：
    图片实际是作为一条 `doc_kind="image"` 的证据片段并入 `hits`，因此这里只需检测它、
    在系统提示词里补一句「附带图片同样是可用依据」。
    """
    if not hits:
        return Answer(
            question=question,
            text=FALLBACK_NO_EVIDENCE,
            hits=[],
            citations=[],
            used_llm=False,
            status=STATUS_NO_EVIDENCE,
            image_insight=image_insight,
        )
    if llm is None:
        if settings is None:
            raise ValueError("answer_question 需要 llm 或 settings 之一")
        llm = build_llm(settings)

    from langchain_core.messages import HumanMessage, SystemMessage

    system = SYSTEM_PROMPT
    if any((getattr(h, "metadata", None) or {}).get("doc_kind") == "image" for h in hits):
        system = SYSTEM_PROMPT + "\n\n" + IMAGE_NOTE  # 纯文本路径不含 image 证据 → 提示词一字不改
    messages = [SystemMessage(content=system), HumanMessage(content=build_user_prompt(question, hits))]
    response = llm.invoke(messages)
    text = response.content if isinstance(response.content, str) else str(response.content)
    text = text.strip()

    receipt = parse_no_answer(text)
    if receipt is not None:
        status = STATUS_OUT_OF_SCOPE if receipt["scope"] == "out_of_scope" else STATUS_IN_SCOPE_GAP
        return Answer(
            question=question,
            text=FALLBACK_OUT_OF_SCOPE if status == STATUS_OUT_OF_SCOPE else FALLBACK_IN_SCOPE_GAP,
            hits=list(hits),
            citations=[],
            used_llm=True,
            status=status,
            gap_reason=receipt["reason"],
            image_insight=image_insight,
        )
    return Answer(
        question=question,
        text=text,
        hits=list(hits),
        citations=extract_citations(text),
        used_llm=True,
        status=STATUS_ANSWERED,
        image_insight=image_insight,
    )
