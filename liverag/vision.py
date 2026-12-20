"""视觉层（vision）：把「用户随问题附带的图片」转成一段**结构化洞察文本**，
再并入下游的文本检索 / 生成链路。

第一性原理（决定了本文件长什么样）
-------------------------------------------------
本项目的回答模型由 `LLM_PROVIDER` 决定，默认是 **deepseek（不支持读图）**；
「看图」这件事必须交给一个**有视觉能力的模型**（Vision-Language Model, VLM）。
两条路：
  (a) 把整条链路换成 VLM —— 会破坏「纯文本链路零回归」，且让文本问答也依赖一个更贵、更慢的模型；
  (b) 用一个独立的 vision 前置节点，把图片「翻译」成文本洞察，下游一切照旧。
本项目选 (b)：**图片能力与回答模型解耦**。

    image ──► VLM(qwen3-vl-plus) ──► 洞察 {summary, ocr_text, domain_hint, search_terms}
             │                                        │
             │                                        ├──► 并入检索（增强 query）
             │                                        └──► 并入上下文（可被 [n] 引用）
             └── 无图时该节点根本不执行，纯文本链路一字不改

可插拔 + 离线可测（沿用 `embeddings.py` 的范式）
-------------------------------------------------
  · `DashScopeVision`：真实后端，OpenAI 兼容模式调 `qwen3-vl-plus`
  · `FakeVision`：测试/离线后端，确定性返回一段可断言的洞察（0 网络、0 额度）

洞察的文本契约
-------------------------------------------------
模型被要求**只输出一个 JSON 对象**（便于解析、便于断言）：
    {"summary": "...", "ocr_text": "...", "domain_hint": "...", "search_terms": ["..."]}
解析失败时降级：把模型原文当成 summary，**绝不**因格式跑偏而让整条链路 500。
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path

BACKENDS = ("dashscope", "fake")

VISION_PROMPT = """你在看一张用户随问题附带的图片，该图片是回答问题的重要依据。

请严格按下面的 JSON 结构输出，**不要输出 JSON 以外的任何文字**：
{
  "summary": "一句话描述图片内容（语言跟随用户问题）",
  "ocr_text": "逐字抄录图中可读到的关键文字；没有文字则填空字符串",
  "domain_hint": "这张图大致属于什么领域，例如 TikTok LIVE 规则、直播界面、数据图表",
  "search_terms": ["用于检索知识库的关键词", "中英文皆可，2-6 个"]
}

要求：
- 只描述你真正看到的；看不清就如实说看不清，不要臆测。
- `ocr_text` 必须**逐字**抄录，不要翻译、不要改写。
- `search_terms` 用于在知识库里找依据，尽量给出图中出现的关键名词。

用户的问题是：{question}"""


def to_data_url(image, mime: str | None = None) -> str:
    """把图片（bytes / 路径）编码成 `data:<mime>;base64,...` 内联 URL。

    与 F5（05-multimodal-rag-chatbot）的 `to_data_url` 同构：VLM 走 OpenAI 兼容接口，
    图片既可给 URL 也可内联 base64——单机 demo 用内联最省事（无需图床、无需上传）。
    """
    if isinstance(image, (str, Path)):
        p = Path(image)
        raw = p.read_bytes()
        if mime is None:
            mime = mimetypes.guess_type(p.name)[0]
    else:
        raw = bytes(image)
    mime = mime or "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass
class VisionInsight:
    """VLM 对一张图片的结构化洞察。字段顺序即 `as_context()` 的渲染顺序。"""

    summary: str = ""
    ocr_text: str = ""
    domain_hint: str = ""
    search_terms: list[str] = field(default_factory=list)
    raw: str = ""            # 模型原始输出，便于排错（不进 to_dict）
    used_vlm: bool = False

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "ocr_text": self.ocr_text,
            "domain_hint": self.domain_hint,
            "search_terms": list(self.search_terms),
            "used_vlm": self.used_vlm,
        }

    def as_context(self) -> str:
        """拼成一段可读的「图片洞察」文本，用于并入参考资料。"""
        parts = []
        if self.summary:
            parts.append(f"图片内容：{self.summary}")
        if self.ocr_text:
            parts.append(f"图中文字：{self.ocr_text}")
        if self.domain_hint:
            parts.append(f"所属领域：{self.domain_hint}")
        return "；".join(parts) if parts else "（未能从图片中提取到有效信息）"


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_insight(text: str) -> VisionInsight:
    """从模型输出里解析 JSON 洞察；失败则降级为「整段文本当 summary」。"""
    if not text:
        return VisionInsight(used_vlm=True)
    m = _JSON_RE.search(text)
    if m:
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            terms = data.get("search_terms") or []
            if isinstance(terms, str):
                terms = [terms]
            return VisionInsight(
                summary=str(data.get("summary", "")).strip(),
                ocr_text=str(data.get("ocr_text", "")).strip(),
                domain_hint=str(data.get("domain_hint", "")).strip(),
                search_terms=[str(t).strip() for t in terms if str(t).strip()],
                raw=text,
                used_vlm=True,
            )
    return VisionInsight(summary=text.strip(), raw=text, used_vlm=True)


class DashScopeVision:
    """真实后端：OpenAI 兼容模式调百炼 `qwen3-vl-plus`。

    `llm` 可注入（离线测试用假模型）；不注入时按配置构造真实 `ChatOpenAI`。
    消息体为**多模态 content 块**：[{text}, {image_url: data:...}]，图文一起送。
    """

    def __init__(self, *, model: str, api_key: str, base_url: str, llm=None) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self._llm = llm

    def _build_llm(self):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=0,
        )

    def describe(self, image, *, mime: str | None = None, question: str = "") -> VisionInsight:
        from langchain_core.messages import HumanMessage

        data_url = to_data_url(image, mime)
        llm = self._llm or self._build_llm()
        message = HumanMessage(
            content=[
                {"type": "text", "text": VISION_PROMPT.replace("{question}", question or "（未提供）")},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        )
        resp = llm.invoke([message])
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return parse_insight(text)


class FakeVision:
    """测试/离线后端：不联网，返回确定性洞察，并记录被调用的图片与问题。

    与 `FakeEmbeddings` 同一取向——只测「管线是否通」，不评估识图质量。
    """

    def __init__(self, insight: VisionInsight | None = None) -> None:
        self._insight = insight or VisionInsight(
            summary="（假图）一张 TikTok LIVE 规则示意截图",
            ocr_text="TikTok LIVE rules",
            domain_hint="TikTok LIVE 规则",
            search_terms=["followers", "LIVE"],
            used_vlm=True,
        )
        self.calls: list[tuple] = []

    def describe(self, image, *, mime: str | None = None, question: str = "") -> VisionInsight:
        self.calls.append((type(image).__name__, mime, question))
        return self._insight


def build_vision(settings):
    """按配置构造视觉后端。"""
    backend = getattr(settings, "vision_backend", "dashscope")
    if backend == "fake":
        return FakeVision()
    if backend == "dashscope":
        settings.require_dashscope_key()
        return DashScopeVision(
            model=settings.vl_model,
            api_key=settings.qwen_api_key,
            base_url=settings.qwen_base_url,
        )
    raise ValueError(f"未知视觉后端 {backend!r}，可选 {BACKENDS}")


# --------------------------------------------------------------------------- #
# 与下游（检索 / 生成）对接的两个纯函数
# --------------------------------------------------------------------------- #
def _terms_of(insight) -> list[str]:
    """从洞察（对象或 dict）里取检索词。"""
    if not insight:
        return []
    raw = insight.get("search_terms") if isinstance(insight, dict) else getattr(insight, "search_terms", None)
    return [t for t in (raw or []) if t]


def _as_insight(insight) -> VisionInsight:
    """把洞察归一成 `VisionInsight`（兼容编排状态里存的 dict 形态）。"""
    if isinstance(insight, VisionInsight):
        return insight
    if isinstance(insight, dict):
        return VisionInsight(
            summary=insight.get("summary", ""),
            ocr_text=insight.get("ocr_text", ""),
            domain_hint=insight.get("domain_hint", ""),
            search_terms=list(insight.get("search_terms") or []),
            used_vlm=bool(insight.get("used_vlm", False)),
        )
    raise TypeError(f"无法识别的图片洞察类型：{type(insight)!r}")


def augment_query(question: str, insight) -> str:
    """把图片洞察的检索词并入查询，帮助「图里写了什么」能被检索命中。

    无洞察、或洞察没给出检索词 → 原样返回，保证纯文本路径零改动。
    """
    terms = _terms_of(insight)
    if not terms:
        return question
    return f"{question} {' '.join(terms)}".strip()


def insight_to_hit(insight):
    """把图片洞察变成一条可引用的「证据片段」（复用 Hit，使下游零改动即可引用）。

    关键在 `metadata["doc_kind"] == "image"`：`generate` 据此在系统提示词里补一句
    「附带的图片同样是可用依据」，而**纯文本路径不含该标记，提示词一字不改**。
    """
    from .retrieve import Hit

    ins = _as_insight(insight)
    return Hit(
        chunk_id="image::0000",
        text=ins.as_context(),
        metadata={
            "chunk_id": "image::0000",
            "doc_id": "image",
            "doc_kind": "image",
            "title": "用户附带图片",
            "heading": "",
            "page_url": "",
        },
        score=1.0,
    )
