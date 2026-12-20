"""语料加载与定长切块（Q16=a：800 字符 / 100 重叠）。

为什么仍然解析 YAML front-matter？
-------------------------------------------------
这不是「结构感知切块」（那是 Q16=b），而是**引用（citation）的前提**：
评测集要算 `citation 正确率`，就必须知道每个 chunk 来自哪个页面、标题是什么、
面包屑路径是什么。所以 front-matter 里的 `title / page_url / breadcrumb / category`
会原样挂到每个 chunk 的 metadata 上，作为「来源凭证」。

切块策略（Q16=a）
-------------------------------------------------
`RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)`，
分隔符优先级 `\n\n → \n → 。 → ". " → " "`：
**目标尺寸固定，但尽量在自然边界断开**——这是业界最常见的「定长切块」实践。
副作用（设计文档里如实记录）：FAQ 里一条「一问一答」可能被切到两块，或两条问答被合并进一块。

chunk_id 形如 `<相对路径>::<序号>`，**确定性生成**：同样的语料 + 同样的参数 → 同样的 id 集合。
这使得「语料指纹」（corpus_fingerprint）可作为评测指标的可追溯依据。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 爬虫产物（索引表 / 链接清单），无政策正文；仍进库，但打上 doc_kind=index 标记，
# 便于将来做「剔除索引类文件」的对照实验。
INDEX_DOCS = {"cg_posts_index.md", "overview_child_links.md"}

_FRONT_MATTER_RE = re.compile(r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_SEPARATORS = ["\n\n", "\n", "。", ". ", " "]


def parse_front_matter(text: str) -> tuple[dict, str]:
    """拆出 YAML front-matter 与正文。解析失败时不抛错，按「无 front-matter」处理。"""
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, text[match.end():]


def _nearest_heading(body: str, index: int) -> str:
    """回溯 chunk 起点之前的最后一个 markdown 标题，作为「本节标题」写进 metadata。"""
    last = ""
    for m in _HEADING_RE.finditer(body, 0, max(index, 1)):
        last = m.group(2).strip()
    return last


def iter_source_docs(knowledge_dir: Path, *, exclude_index_docs: bool = False) -> list[Document]:
    """把一个文件读成一份 Document（正文 + 来源 metadata）。

    `exclude_index_docs=True` 时跳过爬虫索引类文件（见 INDEX_DOCS）：
    它们没有政策正文，却是全库唯一含中文的文本，会把中文提问的 BM25 名次刷满。
    """
    knowledge_dir = Path(knowledge_dir)
    if not knowledge_dir.is_dir():
        raise FileNotFoundError(f"语料目录不存在：{knowledge_dir}")

    docs: list[Document] = []
    for path in sorted(knowledge_dir.rglob("*.md")):
        is_index = path.name in INDEX_DOCS
        if is_index and exclude_index_docs:
            continue
        raw = path.read_text(encoding="utf-8")
        front, body = parse_front_matter(raw)
        body = body.strip()
        doc_id = path.relative_to(knowledge_dir).as_posix()
        first_line = next((ln for ln in body.splitlines() if ln.strip()), "")
        docs.append(
            Document(
                page_content=body,
                metadata={
                    "doc_id": doc_id,
                    "title": str(front.get("title") or first_line.lstrip("# ").strip()),
                    "page_url": str(front.get("page_url") or ""),
                    "breadcrumb": str(front.get("breadcrumb") or ""),
                    "category": str(front.get("category") or ""),
                    "language": str(front.get("language") or ""),
                    "doc_kind": "index" if is_index else "content",
                    "char_len": len(body),
                },
            )
        )
    return docs


def build_chunks(
    knowledge_dir: Path,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    exclude_index_docs: bool = False,
) -> list[Document]:
    """定长切块，并把来源信息与块序号写进 metadata。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
    )

    chunks: list[Document] = []
    for doc in iter_source_docs(knowledge_dir, exclude_index_docs=exclude_index_docs):
        body = doc.page_content
        pieces = splitter.split_text(body)
        total = len(pieces)
        cursor = 0
        for index, piece in enumerate(pieces):
            start = body.find(piece, max(cursor - chunk_overlap, 0))
            start = start if start >= 0 else cursor
            cursor = start + len(piece)
            meta = dict(doc.metadata)
            meta.update(
                {
                    "chunk_id": f"{doc.metadata['doc_id']}::{index:04d}",
                    "chunk_index": index,
                    "chunk_total": total,
                    "heading": _nearest_heading(body, start),
                    "char_len": len(piece),
                }
            )
            chunks.append(Document(page_content=piece, metadata=meta))
    return chunks


def corpus_fingerprint(chunks: list[Document]) -> str:
    """语料 + 切块参数的指纹：任何语料或切块改动都会改变它，使历史指标可追溯。"""
    digest = hashlib.sha256()
    for doc in sorted(chunks, key=lambda d: d.metadata["chunk_id"]):
        digest.update(doc.metadata["chunk_id"].encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hashlib.sha1(doc.page_content.encode("utf-8")).digest())
    return digest.hexdigest()


def corpus_stats(chunks: list[Document]) -> dict:
    docs = {d.metadata["doc_id"] for d in chunks}
    index_chunks = sum(1 for d in chunks if d.metadata.get("doc_kind") == "index")
    lengths = [d.metadata["char_len"] for d in chunks]
    return {
        "chunk_count": len(chunks),
        "doc_count": len(docs),
        "index_chunk_count": index_chunks,
        "total_chars": sum(lengths),
        "avg_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
    }
