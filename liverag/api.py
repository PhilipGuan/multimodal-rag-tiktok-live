"""FastAPI：两个端点（Q11=b）。

    POST /retrieve  只召回，返回片段 + 名次 + 分数（用来观察「检索本身」好不好）
    POST /answer    召回 + 生成，返回答案 + 引用 + 用到的上下文（完整链路）；可附带图片
    GET  /healthz   健康检查（含索引状态与语料指纹）

`/answer` 可附带一张图片（`image_base64`，兼容裸 base64 与 data URL）：给了就走「图片理解」链路——
先由 VLM 出结构化洞察、增强检索并作为可引用证据，**不强化引导、图片是可选项**（详见 `liverag/vision.py`）。

`/answer` 走 «检索 → 生成 →（命中缺口?）裁判复核 → 记账» 的显式编排图（见 `liverag/graph.py`），
并把「范围内但暂无资料」（Type-3）的提问写进缺口台账
（`evals/knowledge_gaps.jsonl`，见 `liverag/gaps.py`），响应里用 `gap` 字段回报。
其中**可答性裁判只在缺口态才跑**（避免与哨兵重复计费）；裁判判定「其实答得上」时不记账，
并把结论放进响应的 `gap_verdict` 字段。

为什么只有两个端点：教学型 demo 的重点是链路，`ingest` 与 `eval` 是一次性动作，
留在 CLI 更合适——把它们塞进 HTTP 只会逼你想任务队列、进度回传这些与教学目标无关的东西。
"""

from __future__ import annotations

import base64

from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .pipeline import Pipeline, load_pipeline


class RetrieveRequest(BaseModel):
    query: str = Field(..., description="检索词（可用中文或英文）")
    k: int | None = Field(default=None, ge=1, le=50, description="返回条数，默认取配置值")
    mode: str = Field(default="hybrid", description="hybrid | vector | bm25")


class AnswerRequest(BaseModel):
    question: str = Field(..., description="用户问题（可用中文或英文）")
    k: int | None = Field(default=None, ge=1, le=50)
    mode: str = Field(default="hybrid", description="hybrid | vector | bm25")
    image_base64: str | None = Field(
        default=None,
        description="可选：随问题附带的图片（base64，兼容裸串与 `data:image/png;base64,...` 两种形态）",
    )
    image_mime: str | None = Field(default=None, description="可选：图片 MIME，缺省按 PNG 处理")


def decode_image_base64(data: str) -> bytes:
    """解码前端传来的图片：兼容裸 base64 与 `data:...;base64,...` 两种形态。"""
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    return base64.b64decode(data)


def hit_to_dict(hit, index: int) -> dict:
    return {
        "n": index,
        "chunk_id": hit.chunk_id,
        "score": round(hit.score, 6),
        "channels": hit.channels,
        "title": hit.metadata.get("title", ""),
        "heading": hit.metadata.get("heading", ""),
        "page_url": hit.metadata.get("page_url", ""),
        "doc_id": hit.metadata.get("doc_id", ""),
        "text": hit.text,
    }


def create_app(settings: Settings | None = None):
    """构造 FastAPI 应用。索引在第一次请求时惰性加载，避免启动即失败。"""
    from fastapi import FastAPI

    app = FastAPI(title="liverag · TikTok LIVE 知识库 RAG", version="1.0.0")
    state: dict[str, Pipeline] = {}

    def pipeline() -> Pipeline:
        if "p" not in state:
            state["p"] = load_pipeline(settings or get_settings())
        return state["p"]

    # 编排图：把 retrieve → answer →（命中缺口?）judge → record_gap 串成显式工作流
    # （见 liverag/graph.py）。首次请求时惰性编译并缓存；三个节点委托给惰性加载的
    # pipeline 与模块级函数，保持「导入即生效」的可 monkeypatch 性（离线测试用）。
    graph_cache: dict = {}

    def judge_fn(question, hits):
        """可答性裁判——**仅在哨兵判为缺口时**才被图的 judge 节点调用，故不会重复计费。

        属「尽力而为」的复核：未配置 Key / 网络异常时返回 None，图会保守地按哨兵结论记账，
        避免因裁判故障而漏记真实缺口。
        """
        from .judge import build_answerability_judge

        try:
            return build_answerability_judge(pipeline().settings)(question, hits)
        except Exception:
            return None

    def answer_graph():
        if "g" not in graph_cache:
            from .generate import answer_question
            from .gaps import record_gap
            from .graph import build_graph

            graph_cache["g"] = build_graph(
                settings or get_settings(),
                retrieve_fn=lambda q, mode, top_k: pipeline().retrieve(q, mode=mode, top_k=top_k),
                answer_fn=lambda q, hits: answer_question(q, hits, settings=pipeline().settings),
                record_fn=lambda q, hits, mode, reason: record_gap(
                    q, settings=pipeline().settings, mode=mode, reason=reason, hits=hits
                ),
                judge_fn=judge_fn,
            )
        return graph_cache["g"]

    @app.get("/healthz")
    def healthz() -> dict:
        try:
            p = pipeline()
        except FileNotFoundError as exc:
            return {"status": "no_index", "detail": str(exc)}
        return {
            "status": "ok",
            "corpus_size": p.corpus_size,
            "mode": "hybrid(向量+BM25→RRF)",
            "settings": {
                "embedding_model": p.settings.embedding_model,
                "llm_provider": p.settings.llm_provider,
                "llm_model": p.settings.llm_model,
            },
        }

    @app.post("/retrieve")
    def retrieve(req: RetrieveRequest) -> dict:
        hits = pipeline().retrieve(req.query, mode=req.mode, top_k=req.k)
        return {
            "query": req.query,
            "mode": req.mode,
            "count": len(hits),
            "hits": [hit_to_dict(h, i) for i, h in enumerate(hits, start=1)],
        }

    @app.post("/answer")
    def answer(req: AnswerRequest) -> dict:
        from .graph import ask as graph_ask

        # 图片是可选：给了才解码并透传，图里有图才走 vision 节点（无图→纯文本零回归）。
        image = decode_image_base64(req.image_base64) if req.image_base64 else None
        out = graph_ask(
            answer_graph(), req.question, mode=req.mode, top_k=req.k,
            image=image, image_mime=req.image_mime,
        )
        payload = {"mode": req.mode, **out["answer"]}

        # 有图时回报结构化洞察（summary / ocr_text / domain_hint / search_terms），供前端展示「看懂了什么」。
        if out.get("vision"):
            payload["image_insight"] = out["vision"]

        # 缺口态才会走裁判节点：把复核结论回报给前端（answerable=True 表示判定为误报，未记账）。
        verdict = out.get("verdict")
        if verdict is not None:
            payload["gap_verdict"] = verdict

        # Type-3（范围内但暂无资料）：图上已写缺口台账，这里把回执回报给前端（话术在 text 里已承诺回联）。
        gap = out.get("gap")
        if gap:
            payload["gap"] = {
                "recorded": True,
                "asked_at": gap["asked_at"],
                "asked_count": gap["asked_count"],
            }
        return payload

    return app


app = None  # 供 `uvicorn liverag.api:app` 使用时会由 CLI 用工厂函数启动
