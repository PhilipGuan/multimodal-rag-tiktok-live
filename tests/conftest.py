"""pytest 公共夹具：**全程离线**（FakeEmbeddings，0 网络、0 额度、毫秒级）。

设计原则
-------------------------------------------------
单测只回答一个问题：「管线逻辑对不对？」
至于「语义召准不准」，那是 `evals/` 里冻结评测集的职责，不在单测范围。

所以这里用一份**极小的人工语料** + `FakeEmbeddings` 建一个内存向量库，
既不联网也不读 `index_cache/`，任何人 clone 下来都能秒跑。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:  # 让 `import liverag` 生效
    sys.path.insert(0, str(PROJECT_ROOT))

from liverag.embeddings import FakeEmbeddings  # noqa: E402
from liverag.retrieve import HybridRetriever  # noqa: E402

# 四条人工语料：两条英文 FAQ、一条英文政策、一条含中文的「索引类」文件
SAMPLE_DOCS: list[Document] = [
    Document(
        page_content="To use LIVE on TikTok, you must have 1,000 followers to go LIVE.",
        metadata={
            "chunk_id": "faq::0000",
            "doc_id": "faq.md",
            "title": "LIVE FAQ",
            "heading": "Who can use LIVE",
            "page_url": "https://example.test/faq",
            "doc_kind": "content",
        },
    ),
    Document(
        page_content="LIVE replays are saved recordings available to view for 30 days.",
        metadata={
            "chunk_id": "faq::0001",
            "doc_id": "faq.md",
            "title": "LIVE FAQ",
            "heading": "Replays",
            "page_url": "https://example.test/faq",
            "doc_kind": "content",
        },
    ),
    Document(
        page_content="You must be at least 18 years old to go LIVE and send Gifts.",
        metadata={
            "chunk_id": "policy::0000",
            "doc_id": "policy.md",
            "title": "Accounts and Features",
            "heading": "TikTok LIVE",
            "page_url": "https://example.test/policy",
            "doc_kind": "content",
        },
    ),
    Document(
        page_content="共发现 17 条候选链接。overview child links",
        metadata={
            "chunk_id": "cg_posts_index.md::0000",
            "doc_id": "cg_posts_index.md",
            "title": "Community Guidelines Posts Index",
            "heading": "",
            "page_url": "",
            "doc_kind": "index",
        },
    ),
]


@pytest.fixture
def embeddings() -> FakeEmbeddings:
    return FakeEmbeddings(dim=32)


@pytest.fixture
def store(embeddings):
    """内存版 Chroma（不落盘），灌入 SAMPLE_DOCS。"""
    from langchain_chroma import Chroma

    s = Chroma(collection_name="test-liverag", embedding_function=embeddings)
    s.add_documents(SAMPLE_DOCS, ids=[d.metadata["chunk_id"] for d in SAMPLE_DOCS])
    return s


@pytest.fixture
def retriever(store) -> HybridRetriever:
    return HybridRetriever.from_store(store)
