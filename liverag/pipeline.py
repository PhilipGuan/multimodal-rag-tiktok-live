"""编排层：把「装配置 → 建/加载索引 → 召回 → 生成」串成一条可复用的流水线。

CLI、FastAPI、评测脚本三个调用方都走这里，避免同一段加载逻辑写三遍。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings, get_settings
from .embeddings import build_embeddings
from .retrieve import HybridRetriever

INDEX_META_NAME = "index_meta.json"
MODES = HybridRetriever.MODES


@dataclass
class Pipeline:
    settings: Settings
    embeddings: object
    store: object
    retriever: HybridRetriever
    vision_engine: object | None = None  # 惰性构建的视觉后端（仅在有图时才需要）

    @property
    def corpus_size(self) -> int:
        return len(self.retriever.ids)

    def retrieve(self, query: str, *, mode: str = "hybrid", top_k: int | None = None):
        s = self.settings
        return self.retriever.retrieve(
            query,
            mode=mode,
            vector_top_k=s.vector_top_k,
            bm25_top_k=s.bm25_top_k,
            rrf_k=s.rrf_k,
            final_top_k=top_k or s.final_top_k,
        )

    def vision(self):
        """惰性构建并缓存视觉后端（无图时从不触发，纯文本场景零额外成本）。"""
        if self.vision_engine is None:
            from .vision import build_vision

            self.vision_engine = build_vision(self.settings)
        return self.vision_engine

    def describe_image(self, image, *, mime: str | None = None, question: str = ""):
        return self.vision().describe(image, mime=mime, question=question)

    def ask(self, question: str, *, mode: str = "hybrid", top_k: int | None = None, llm=None,
            image=None, image_mime: str | None = None):
        """召回 + 生成。给了 `image` → 先出图片洞察，增强检索并作为可引用证据；不给 → 纯文本链路原样。"""
        from .generate import answer_question
        from .vision import augment_query, insight_to_hit

        insight = self.describe_image(image, mime=image_mime, question=question) if image is not None else None
        query = augment_query(question, insight) if insight else question
        hits = self.retrieve(query, mode=mode, top_k=top_k)
        if insight:
            hits = [insight_to_hit(insight)] + hits
        return answer_question(
            question,
            hits,
            llm=llm,
            settings=self.settings,
            image_insight=insight.to_dict() if insight else None,
        )


def index_meta_path(settings: Settings) -> Path:
    return settings.index_dir / INDEX_META_NAME


def load_pipeline(settings: Settings | None = None) -> Pipeline:
    settings = settings or get_settings()
    embeddings = build_embeddings(settings)
    from .store import load_store

    store = load_store(embeddings, settings.index_dir)
    return Pipeline(settings=settings, embeddings=embeddings, store=store, retriever=HybridRetriever.from_store(store))


def ingest(settings: Settings | None = None, *, verbose: bool = True) -> dict:
    """重建索引：读语料 → 切块 → 嵌入 → 落盘，并写一份可追溯的元信息。"""
    settings = settings or get_settings()
    from .chunking import build_chunks, corpus_fingerprint, corpus_stats
    from .store import build_index

    embeddings = build_embeddings(settings)
    chunks = build_chunks(
        settings.knowledge_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        exclude_index_docs=settings.exclude_index_docs,
    )
    stats = corpus_stats(chunks)
    fingerprint = corpus_fingerprint(chunks)

    build_index(chunks, embeddings, settings.index_dir)

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_fingerprint": fingerprint,
        "chunk_count": stats["chunk_count"],
        "doc_count": stats["doc_count"],
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "exclude_index_docs": settings.exclude_index_docs,
        "embeddings_backend": settings.embeddings_backend,
        "embedding_model": settings.embedding_model if settings.embeddings_backend == "dashscope" else "fake",
        "embedding_dimensions": stats_embedding_dim(settings),
        "stats": stats,
    }
    meta_path = index_meta_path(settings)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(f"语料文件数      : {stats['doc_count']}")
        print(f"切块数          : {stats['chunk_count']}（其中索引类文件 {stats['index_chunk_count']} 块）")
        print(f"平均/最大块长   : {stats['avg_chars']} / {stats['max_chars']} 字符")
        print(f"语料指纹        : {fingerprint[:16]}…")
        print(f"索引已落盘      : {settings.index_dir}")
    return meta


def stats_embedding_dim(settings: Settings) -> int:
    return settings.embedding_dimensions if settings.embeddings_backend == "dashscope" else settings.fake_dim


def read_index_meta(settings: Settings | None = None) -> dict | None:
    settings = settings or get_settings()
    path = index_meta_path(settings)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
