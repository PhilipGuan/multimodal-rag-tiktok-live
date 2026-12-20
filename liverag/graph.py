"""编排层（阶段 1）：把现有纯函数编成一张**显式工作流图**（LangGraph StateGraph）。

为什么加这一层
--------------------------------
项目的核心逻辑一直是「命令式线性链」：`Pipeline.ask = retrieve → answer_question`，
分支靠解析模型输出的**无答案哨兵**（见 `liverag/generate.py` 的哨兵协议）。

本模块**不改这些纯函数**，只在它们外面套一层薄图：

    START ─┬─(带图片?)─► vision ─┐
           └─(无图)─────────────┴─► retrieve → answer ──(status == in_scope_gap?)──► record_gap → END
                                                       └──(其他状态)──────────────────────────────► END

· `vision` 节点**仅在用户附带图片时才进入**：用 VLM（`qwen3-vl-plus`）把图片转成结构化洞察文本，
  再把它并入检索查询（增强召回）与上下文（可被 `[n]` 引用）。**无图时该节点根本不执行**，
  纯文本链路一字不改（零回归）——这是「图片能力与回答模型解耦」的落点，见 `liverag/vision.py`。

节点都是「调一次现有函数 + 返回增量 dict」，因此：
  · 现有纯函数单测不受影响；
  · 将来要加 query 改写 / rerank / 多轮 / HITL，只需 `add_node` / `add_edge`，不动核心。

最终状态（机器可读）：
    {"question", "mode", "top_k", "vision", "hits", "answer": {...}, "verdict": {...} | None, "gap": {...} | None}
其中 `answer` 即 `Answer.to_dict()`；`vision` 仅在有图时非空；`verdict` 仅阶段 2 有裁判时才有；`gap` 仅在记账时非空。

阶段 2（可选：传入 `judge_fn` 即启用）——「仅缺口态才跑裁判」
--------------------------------
只有哨兵已判定 `in_scope_gap` 时，才插入裁判节点复核，从而避免「哨兵 + 裁判」重复计费：

    START → retrieve → answer ─(in_scope_gap?)→ judge ─(answerable?)→ record_gap → END
                              │                        └(answerable=True)──────────► END
                              └(其他状态)───────────────────────────────────────────► END

· `judge_fn(question, hits) -> AnswerabilityVerdict`（见 `liverag/judge.py`）；
· 裁判说「其实答得上」（answerable=True）→ 认定为模型误判，**不记账**，避免污染缺口台账；
· 裁判返回 None（不可用 / 未配置）→ 保守地按哨兵结论记账，不丢真实缺口。

阶段 3（本模块未含，按需再加）
--------------------------------
· `compile(checkpointer=...)` + `interrupt`，做「人工确认草稿答案后回联」。
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class RagState(TypedDict, total=False):
    """图内共享状态。字段皆可选，由各节点逐步填入。"""

    question: str
    mode: str
    top_k: int | None
    image: object          # 用户随问题附带的图片（bytes / 路径）；无图则 None
    image_mime: str | None
    vision: dict | None    # vision 节点产出的结构化洞察（仅在有图时非空）
    hits: list
    answer: dict
    verdict: dict | None
    gap: dict | None


def _as_dict(obj) -> dict:
    """把裁判返回的对象归一成 dict：兼容 pydantic v2(`model_dump`)/v1(`dict`)/普通映射。"""
    if obj is None:
        return {}
    for attr in ("model_dump", "dict"):
        if hasattr(obj, attr):
            return getattr(obj, attr)()
    return dict(obj)


def build_graph(settings, *, retrieve_fn=None, answer_fn=None, record_fn=None, judge_fn=None, vision_fn=None):
    """构建并编译编排图。

    `settings` 仅用于给默认实现注入配置；五个 `*_fn` 允许**离线注入假件**（测试用）：
      · retrieve_fn(question, mode, top_k)          -> list[Hit]
      · answer_fn(question, hits)                    -> Answer（或任何带 .to_dict() 的对象）
      · record_fn(question, hits, mode, reason)      -> dict（record_gap 的返回）
      · judge_fn(question, hits)                     -> AnswerabilityVerdict | None（可选）
      · vision_fn(question, image, mime)             -> VisionInsight（或带 .to_dict() 的对象；可选）

    不传 `judge_fn` → 阶段 1（哨兵路由）；传了 → 阶段 2（仅在缺口态插入裁判节点复核）。
    仅在状态里带 `image` 时才进 `vision` 节点；无图则纯文本链路原样（零回归）。
    """
    from .generate import STATUS_IN_SCOPE_GAP
    from .vision import augment_query, insight_to_hit

    if retrieve_fn is None:
        from .pipeline import load_pipeline

        pipe = load_pipeline(settings)

        def retrieve_fn(question, mode, top_k):  # noqa: F811 —— 默认实现
            return pipe.retrieve(question, mode=mode, top_k=top_k)

    if answer_fn is None:
        from .generate import answer_question

        def answer_fn(question, hits):  # noqa: F811 —— 默认实现
            return answer_question(question, hits, settings=settings)

    if record_fn is None:
        from .gaps import record_gap

        def record_fn(question, hits, mode, reason):  # noqa: F811 —— 默认实现
            return record_gap(question, settings=settings, mode=mode, reason=reason, hits=hits)

    if vision_fn is None:
        def vision_fn(question, image, mime):  # noqa: F811 —— 默认实现（仅在有图时被调用）
            from .vision import build_vision

            return build_vision(settings).describe(image, mime=mime, question=question)

    def node_vision(state: RagState) -> dict:
        insight = vision_fn(state["question"], state.get("image"), state.get("image_mime"))
        if insight is None:
            return {"vision": None}
        data = insight.to_dict() if hasattr(insight, "to_dict") else _as_dict(insight)
        return {"vision": data}

    def node_retrieve(state: RagState) -> dict:
        insight = state.get("vision")
        query = augment_query(state["question"], insight) if insight else state["question"]
        hits = list(retrieve_fn(query, state.get("mode", "hybrid"), state.get("top_k")))
        if insight:  # 图片洞察作为第 1 条证据前置，供下游 [1] 引用
            hits = [insight_to_hit(insight)] + hits
        return {"hits": hits}

    def node_answer(state: RagState) -> dict:
        ans = answer_fn(state["question"], state["hits"])
        data = ans.to_dict() if hasattr(ans, "to_dict") else dict(ans)
        return {"answer": data}

    def node_record_gap(state: RagState) -> dict:
        reason = state["answer"].get("gap_reason", "")
        rec = record_fn(state["question"], state["hits"], state.get("mode", "hybrid"), reason)
        return {"gap": rec}

    def route_entry(state: RagState) -> str:
        # 有图才先跑 vision 出洞察；无图直接进 retrieve（纯文本零回归）。
        return "vision" if state.get("image") else "retrieve"

    builder = StateGraph(RagState)
    builder.add_node("vision", node_vision)
    builder.add_node("retrieve", node_retrieve)
    builder.add_node("answer", node_answer)
    builder.add_node("record_gap", node_record_gap)
    builder.add_conditional_edges(START, route_entry, {"vision": "vision", "retrieve": "retrieve"})
    builder.add_edge("vision", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("record_gap", END)

    if judge_fn is None:
        # 阶段 1：哨兵直接决定是否记账。
        def route_phase1(state: RagState) -> str:
            in_gap = state["answer"].get("status") == STATUS_IN_SCOPE_GAP
            return "record_gap" if in_gap else END

        builder.add_conditional_edges(
            "answer", route_phase1, {"record_gap": "record_gap", END: END}
        )
    else:
        # 阶段 2：仅在「哨兵判为缺口」时插入裁判节点复核（避免重复计费）。
        def node_judge(state: RagState) -> dict:
            verdict = judge_fn(state["question"], state["hits"])
            return {"verdict": _as_dict(verdict) if verdict is not None else None}

        def route_to_judge(state: RagState) -> str:
            in_gap = state["answer"].get("status") == STATUS_IN_SCOPE_GAP
            return "judge" if in_gap else END

        def route_after_judge(state: RagState) -> str:
            # 裁判说「其实答得上」→ 模型误判，不记账；否则（含裁判不可用）保守记账。
            verdict = state.get("verdict") or {}
            return END if verdict.get("answerable") is True else "record_gap"

        builder.add_node("judge", node_judge)
        builder.add_conditional_edges("answer", route_to_judge, {"judge": "judge", END: END})
        builder.add_conditional_edges(
            "judge", route_after_judge, {"record_gap": "record_gap", END: END}
        )

    return builder.compile()


def ask(graph, question: str, *, mode: str = "hybrid", top_k: int | None = None,
        image=None, image_mime: str | None = None) -> dict:
    """跑一次图，返回最终状态（含 `answer` / `vision` / `verdict` / `gap`，缺省键已补 None 便于读取）。

    `image` 为可选：给了图片（bytes / 路径）→ 先过 vision 节点出洞察；不给 → 纯文本链路原样。
    """
    out = graph.invoke(
        {"question": question, "mode": mode, "top_k": top_k, "image": image, "image_mime": image_mime}
    )
    out.setdefault("answer", {})
    out.setdefault("vision", None)  # 无图时未走 vision 节点，补一个稳定的 None
    out.setdefault("verdict", None)  # 阶段 1 或未走裁判节点时，补一个稳定的 None
    out.setdefault("gap", None)  # 未记账时该节点不执行，这里补一个稳定的 None
    return out
