"""混合召回：向量 top-k + BM25 top-k → RRF 融合（Q17=b）。

为什么要两条腿走路？
-------------------------------------------------
· **向量召回**：擅长「语义相近」，尤其擅长**跨语言**（中文提问 → 英文语料），
  但它对专有名词、精确数字（`1,000 followers`、`18 years`）不够敏感。
· **BM25 召回**：经典词频算法，擅长「精确词命中」，但完全不理解语义，跨语言等于失明。
两条腿互补，英文查询上融合确实能提升排序——这正是评测矩阵 E1/E2/E3 要量化的事。

实测结论（见 evals/report.json，40 条冻结评测集）
-------------------------------------------------
本项目的真实数据**推翻了「融合必然优于单条」的朴素预期**，如实记录如下：

    系统      recall@5    MRR@10     英文 MRR@5   跨语言 recall@5
    vector      0.975     0.8071       0.7962        0.9286
    bm25        0.650     0.4927       0.7260        0.1429   ← 跨语言等于失明
    hybrid      0.950     0.8063       0.8429        0.8571   ← 跨语言反而低于向量

· hybrid 在**英文**上把 MRR 从 0.7962 拉到 0.8429，收益真实。
· hybrid 在**跨语言**上从 0.9286 掉到 0.8571，是**损失**，根因已定位：
  中文查询里夹带的 ASCII 词（如 `已经用掉的 Coins 还能退款吗？` 中的 `Coins`、
  `哪些内容不会被推荐进「For You」信息流？` 中的 `For You`）会让 BM25 命中一批
  「字面沾边、语义无关」的英文片段；RRF 只用名次、且奖励「两通道都出现」，
  于是这些噪声被抬到前面，把向量本已排第 1 的正确答案挤出 top-5（q30 由 #1 掉到 #6）。
· 因此**基线默认仍取 hybrid**（毕竟英文占多数），但 `vector` 模式被保留为
  跨语言场景的对照与退路；是否进一步用 rerank 或通道加权来消除这一损失，
  由评测报告里的显式判据决定（当前未触发，见 evalkit.RERANK_TRIGGER_*）。

为什么用 RRF 融合，而不是把分数加权求和？
-------------------------------------------------
向量返回的是「距离」，BM25 返回的是「词频得分」，**两者量纲不同、不可直接相加**。
RRF（Reciprocal Rank Fusion）只用**名次**不用分数：
    score(d) = Σ_channel 1 / (k + rank_channel(d))          # 本文取 k=60（业界默认）
无须归一化、对量纲免疫，是混合检索里最稳的默认选择。
**代价**（上文的跨语言损失正源于此）：RRF 只看名次、不看分数强弱，
一个「弱通道」的噪声名次与「强通道」的有效名次等权，通道不可靠时反而有害。

中文分词
-------------------------------------------------
BM25 需要切词。英文按空格切即可；中文没有空格，这里用「单字 + 相邻双字（bigram）」，
无需引入 jieba 之类的重型依赖，对短查询足够好用。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """英文取词 + 中文取单字与双字。查询与语料必须用同一个 tokenizer。"""
    lowered = text.lower()
    tokens = _ASCII_WORD.findall(lowered)
    cjk = _CJK_CHAR.findall(lowered)
    tokens.extend(cjk)
    tokens.extend(a + b for a, b in zip(cjk, cjk[1:]))
    return tokens


@dataclass
class Hit:
    """一条召回结果：文本 + 来源 + 名次与融合分。"""

    chunk_id: str
    text: str
    metadata: dict
    score: float = 0.0
    rank_vector: int | None = None
    rank_bm25: int | None = None

    @property
    def channels(self) -> list[str]:
        out = []
        if self.rank_vector is not None:
            out.append(f"向量#{self.rank_vector}")
        if self.rank_bm25 is not None:
            out.append(f"BM25#{self.rank_bm25}")
        return out

    def cite_label(self, index: int) -> str:
        title = self.metadata.get("title") or self.metadata.get("doc_id", "?")
        heading = self.metadata.get("heading") or ""
        return f"[{index}] {title}" + (f" › {heading}" if heading else "")


def rrf_fuse(rankings: dict[str, list[str]], rrf_k: int = 60) -> dict[str, float]:
    """RRF 融合：输入 {通道名: [chunk_id 按名次排列]}，输出 {chunk_id: 融合分}。"""
    fused: dict[str, float] = {}
    for ids in rankings.values():
        for rank, chunk_id in enumerate(ids, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return fused


class HybridRetriever:
    """向量 + BM25 双通道召回器。三种模式：`vector` / `bm25` / `hybrid`，供 E1/E2/E3 对照。"""

    MODES = ("vector", "bm25", "hybrid")

    def __init__(self, store, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        self.store = store
        self.ids = list(ids)
        self.texts = list(texts)
        self.metadatas = list(metadatas)
        self._by_id = {cid: i for i, cid in enumerate(self.ids)}
        corpus_tokens = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    # ------------------------------------------------------------------ #
    @classmethod
    def from_store(cls, store) -> "HybridRetriever":
        from .store import load_corpus

        ids, texts, metadatas = load_corpus(store)
        return cls(store, ids, texts, metadatas)

    # ------------------------------------------------------------------ #
    def _vector_ranking(self, query: str, k: int) -> list[str]:
        pairs = self.store.similarity_search_with_score(query, k=k)  # 距离，越小越近
        out = []
        for doc, _score in pairs:
            cid = doc.metadata.get("chunk_id")
            if cid:
                out.append(cid)
        return out

    def _bm25_ranking(self, query: str, k: int) -> list[str]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in order if scores[i] > 0]

    def _hit(self, chunk_id: str) -> Hit:
        idx = self._by_id[chunk_id]
        return Hit(chunk_id=chunk_id, text=self.texts[idx], metadata=dict(self.metadatas[idx]))

    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        vector_top_k: int = 20,
        bm25_top_k: int = 20,
        rrf_k: int = 60,
        final_top_k: int = 5,
    ) -> list[Hit]:
        if mode not in self.MODES:
            raise ValueError(f"mode 只能是 {self.MODES}，当前为 {mode!r}")

        if mode == "vector":
            ranking = self._vector_ranking(query, vector_top_k if final_top_k > vector_top_k else max(final_top_k, vector_top_k))
            hits = []
            for rank, cid in enumerate(ranking[:final_top_k], start=1):
                hit = self._hit(cid)
                hit.rank_vector = rank
                hit.score = 1.0 / rank
                hits.append(hit)
            return hits

        if mode == "bm25":
            ranking = self._bm25_ranking(query, bm25_top_k)
            hits = []
            for rank, cid in enumerate(ranking[:final_top_k], start=1):
                hit = self._hit(cid)
                hit.rank_bm25 = rank
                hit.score = 1.0 / rank
                hits.append(hit)
            return hits

        # hybrid
        vector_ranking = self._vector_ranking(query, vector_top_k)
        bm25_ranking = self._bm25_ranking(query, bm25_top_k)
        fused = rrf_fuse({"vector": vector_ranking, "bm25": bm25_ranking}, rrf_k=rrf_k)
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:final_top_k]

        rank_vec = {cid: r for r, cid in enumerate(vector_ranking, start=1)}
        rank_bm = {cid: r for r, cid in enumerate(bm25_ranking, start=1)}
        hits = []
        for cid, score in ordered:
            hit = self._hit(cid)
            hit.score = score
            hit.rank_vector = rank_vec.get(cid)
            hit.rank_bm25 = rank_bm.get(cid)
            hits.append(hit)
        return hits
