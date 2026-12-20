"""向量化层单测：FakeEmbeddings 的确定性/区分性、后端选择、维度校验。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from liverag.embeddings import (
    DASHSCOPE_DIMENSIONS,
    DASHSCOPE_MAX_BATCH,
    FakeEmbeddings,
    build_dashscope_embeddings,
    build_embeddings,
)


def test_fake_embeddings_are_deterministic():
    e = FakeEmbeddings(dim=16)
    assert e.embed_query("hello") == e.embed_query("hello")
    assert e.embed_documents(["a", "b"]) == [e.embed_query("a"), e.embed_query("b")]


def test_fake_embeddings_are_distinguishing_and_normalized():
    import math

    e = FakeEmbeddings(dim=16)
    v1, v2 = e.embed_query("alpha"), e.embed_query("beta")
    assert v1 != v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)


def test_fake_embeddings_records_calls():
    e = FakeEmbeddings(dim=8)
    e.embed_documents(["x", "y"])
    e.embed_query("z")
    assert e.calls == ["x", "y", "z"]


def test_fake_and_dashscope_dimension_defaults():
    assert 1024 in DASHSCOPE_DIMENSIONS
    assert DASHSCOPE_MAX_BATCH == 10


def test_build_embeddings_fake_backend():
    s = SimpleNamespace(embeddings_backend="fake", fake_dim=32)
    e = build_embeddings(s)
    assert isinstance(e, FakeEmbeddings)
    assert e.dim == 32


def test_build_embeddings_unknown_backend_raises():
    s = SimpleNamespace(embeddings_backend="nope", fake_dim=8)
    with pytest.raises(ValueError):
        build_embeddings(s)


def test_build_dashscope_embeddings_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        build_dashscope_embeddings(
            model="text-embedding-v4",
            api_key="sk-x",
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            dimensions=999,
        )


def test_build_dashscope_embeddings_sets_bailian_required_flags():
    e = build_dashscope_embeddings(
        model="text-embedding-v4",
        api_key="sk-x",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        dimensions=1024,
    )
    # 百炼要求的两个关键参数：关掉 tiktoken 预处理 + 单批上限 10
    assert e.check_embedding_ctx_length is False
    assert e.chunk_size == DASHSCOPE_MAX_BATCH
