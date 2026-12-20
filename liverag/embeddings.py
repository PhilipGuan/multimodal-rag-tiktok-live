"""向量化后端：DashScope `text-embedding-v4` 与测试用确定性假向量。

为什么做成「可插拔」？
-------------------------------------------------
LangChain 的 `Embeddings` 抽象类只要求两个方法：
    embed_documents(list[str]) -> list[list[float]]   # 批量：建库时用
    embed_query(str)           -> list[float]         # 单条：提问时用
上层零件（Chroma 向量库、检索器、RRF 融合、评测脚本）**只调这两个方法**，
所以把「真实后端」与「测试假后端」写成同一接口的两个实现，就能：
  · 生产/评测走 DashScope（真实语义）
  · pytest 走 FakeEmbeddings（0 网络、0 额度、毫秒级）

隐形的契约（抽象类不管、必须人工保证）
-------------------------------------------------
`embed_query` 与 `embed_documents` 必须**同模型、同维度**。
否则文档向量与查询向量不在同一空间，相似度是纯噪声——
「接口一致 ≠ 语义一致」，这是 RAG 效果差最常见的隐藏原因。

两个百炼必知参数
-------------------------------------------------
· `check_embedding_ctx_length=False`：LangChain 默认先用 tiktoken 把文本编成 token id 数组，
  而百炼只接受「字符串 / 字符串列表」，不关掉会报错。
· `chunk_size=10`：百炼 `text-embedding-v4` 单次请求最多 10 条，LangChain 会据此自动分批。
"""

from __future__ import annotations

import hashlib

import numpy as np
from langchain_core.embeddings import Embeddings

# 百炼 text-embedding-v4 支持的维度
DASHSCOPE_DIMENSIONS = (2048, 1536, 1024, 768, 512, 256, 128, 64)
DASHSCOPE_MAX_BATCH = 10

BACKENDS = ("dashscope", "fake")


def build_dashscope_embeddings(
    *,
    model: str,
    api_key: str,
    base_url: str,
    dimensions: int,
) -> Embeddings:
    """真实后端：OpenAI 兼容模式调用百炼 `text-embedding-v4`。"""
    from langchain_openai import OpenAIEmbeddings

    if dimensions not in DASHSCOPE_DIMENSIONS:
        raise ValueError(f"dimensions 只能是 {DASHSCOPE_DIMENSIONS}，当前为 {dimensions}")

    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,  # 显式传参：避免误读 OPENAI_API_KEY
        base_url=base_url,  # 显式传参：避免误读 OPENAI_BASE_URL
        dimensions=dimensions,
        check_embedding_ctx_length=False,  # 百炼必填
        chunk_size=DASHSCOPE_MAX_BATCH,  # 百炼单次上限 10 条
        max_retries=3,
    )


class FakeEmbeddings(Embeddings):
    """测试/离线后端：同一段文本永远得到同一个确定性向量。

    实现方式：文本 sha256 → 该 hash 作随机种子 → 标准正态取样 → 归一化。
    性质：
      · **确定性**：同文本必得同向量（可写断言）
      · **区分性**：不同文本几乎必然不同向量
      · **非语义**：它不理解语义，因此只适合测「管线是否通」，绝不能用它评效果
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls: list[str] = []  # 记录被调用过的文本，便于测试断言「没有打网络」

    def _vec(self, text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.dim)
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        for t in texts:
            self.calls.append(t)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return self._vec(text)


def build_embeddings(settings) -> Embeddings:
    """按配置构造向量化后端。"""
    backend = settings.embeddings_backend
    if backend == "fake":
        return FakeEmbeddings(dim=settings.fake_dim)
    if backend == "dashscope":
        settings.require_dashscope_key()
        return build_dashscope_embeddings(
            model=settings.embedding_model,
            api_key=settings.qwen_api_key,
            base_url=settings.qwen_base_url,
            dimensions=settings.embedding_dimensions,
        )
    raise ValueError(f"未知向量化后端 {backend!r}，可选 {BACKENDS}")
