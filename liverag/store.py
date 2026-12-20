"""Chroma 持久化向量库：建库（ingest）与加载。

为什么不直接用内存库？
-------------------------------------------------
Chroma 把向量落盘到 `index_cache/chroma/`，这样：
  · `ingest` 只需跑一次（嵌入式调用要花钱、花时间）
  · 后续 `ask` / `serve` / `eval` 直接加载，秒级启动
  · 想要「干净重来」就删掉这个目录，绝不污染语料

注意：chunk_id 是**显式传入**的稳定主键（`<相对路径>::<序号>`），
这样引用（citation）能稳定指回原文位置，而不是 Chroma 随机生成的 uuid。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

COLLECTION_NAME = "tiktok-live"
_ADD_BATCH = 100


def index_exists(index_dir: Path) -> bool:
    return Path(index_dir).is_dir() and any(Path(index_dir).iterdir())


def reset_index(index_dir: Path) -> None:
    """清空索引目录（仅在显式 rebuild 时调用）。"""
    path = Path(index_dir)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def build_index(
    chunks: list[Document],
    embeddings: Embeddings,
    index_dir: Path,
    *,
    collection_name: str = COLLECTION_NAME,
    reset: bool = True,
) -> "object":
    """把 chunks 灌进持久化向量库，返回 Chroma 实例。"""
    from langchain_chroma import Chroma

    index_dir = Path(index_dir)
    if reset:
        reset_index(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(index_dir),
    )
    for start in range(0, len(chunks), _ADD_BATCH):
        batch = chunks[start : start + _ADD_BATCH]
        store.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
    return store


def load_store(
    embeddings: Embeddings,
    index_dir: Path,
    *,
    collection_name: str = COLLECTION_NAME,
):
    """加载已落盘的向量库；索引不存在时给出可执行的修复提示。"""
    from langchain_chroma import Chroma

    index_dir = Path(index_dir)
    if not index_exists(index_dir):
        raise FileNotFoundError(
            f"向量索引不存在：{index_dir}\n"
            f"       请先建库：python -m liverag ingest"
        )
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(index_dir),
    )


def load_corpus(store) -> tuple[list[str], list[str], list[dict]]:
    """从向量库取回 (ids, texts, metadatas)，用于构建 BM25 与引用回溯。

    BM25 是纯本地的词频算法，不需要额外落盘：每次加载时基于语料重建（几千行，毫秒级）。
    """
    raw = store.get(include=["documents", "metadatas"])
    ids = list(raw.get("ids") or [])
    texts = list(raw.get("documents") or [])
    metadatas = [m or {} for m in (raw.get("metadatas") or [])]
    return ids, texts, metadatas
