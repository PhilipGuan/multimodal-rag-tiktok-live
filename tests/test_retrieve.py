"""召回层单测：分词、RRF 融合、三种检索模式。"""

from __future__ import annotations

import pytest

from liverag.retrieve import Hit, HybridRetriever, rrf_fuse, tokenize


# --------------------------------------------------------------------------- #
# 分词
# --------------------------------------------------------------------------- #
def test_tokenize_english_splits_words_and_numbers():
    tokens = tokenize("Have 1,000 Followers!")
    assert "have" in tokens
    assert "followers" in tokens
    assert "1" in tokens and "000" in tokens  # 逗号分段，数字被切成两段
    assert "Have" not in tokens  # 已转小写


def test_tokenize_chinese_makes_single_chars_and_bigrams():
    tokens = tokenize("开直播")
    assert {"开", "直", "播"} <= set(tokens)
    assert {"开直", "直播"} <= set(tokens)


def test_tokenize_mixed_language():
    tokens = tokenize("LIVE 礼物")
    assert "live" in tokens
    assert "礼" in tokens and "物" in tokens


# --------------------------------------------------------------------------- #
# RRF 融合
# --------------------------------------------------------------------------- #
def test_rrf_fuse_math_and_ordering():
    fused = rrf_fuse({"vector": ["x", "y"], "bm25": ["y", "z"]}, rrf_k=60)
    # y 被两条通道同时命中，融合分最高
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["x"] == pytest.approx(1 / 61)
    assert fused["z"] == pytest.approx(1 / 62)
    assert fused["y"] > fused["x"] > fused["z"]


def test_rrf_fuse_single_channel_is_plain_reciprocal():
    fused = rrf_fuse({"vector": ["a", "b"]}, rrf_k=10)
    assert fused["a"] == pytest.approx(1 / 11)
    assert fused["b"] == pytest.approx(1 / 12)


# --------------------------------------------------------------------------- #
# 检索模式
# --------------------------------------------------------------------------- #
def test_bm25_mode_ranks_exact_term_first(retriever):
    hits = retriever.retrieve("followers", mode="bm25", final_top_k=4)
    assert hits, "BM25 应有命中"
    assert hits[0].chunk_id == "faq::0000"
    assert hits[0].rank_bm25 == 1
    assert hits[0].rank_vector is None


def test_bm25_mode_returns_empty_for_pure_chinese_query(retriever):
    # 语料除索引文件外全英文，纯中文查询与英文语料无 token 交集 → BM25 无命中
    hits = retriever.retrieve("多少粉丝才能开直播", mode="bm25")
    assert hits == []


def test_vector_mode_respects_final_top_k(retriever):
    hits = retriever.retrieve("anything", mode="vector", vector_top_k=10, final_top_k=2)
    assert len(hits) == 2
    assert all(h.rank_vector is not None for h in hits)
    assert [h.rank_vector for h in hits] == [1, 2]


def test_hybrid_mode_records_channels_and_is_sorted(retriever):
    hits = retriever.retrieve("followers go LIVE", mode="hybrid", final_top_k=4)
    assert hits
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True), "hybrid 结果必须按融合分降序"
    assert any(h.rank_vector is not None for h in hits)


def test_retrieve_rejects_unknown_mode(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("x", mode="nope")


def test_hit_channels_and_cite_label():
    hit = Hit(
        chunk_id="faq::0000",
        text="t",
        metadata={"title": "LIVE FAQ", "heading": "Who can use LIVE"},
        rank_vector=2,
        rank_bm25=5,
    )
    assert hit.channels == ["向量#2", "BM25#5"]
    assert hit.cite_label(1) == "[1] LIVE FAQ › Who can use LIVE"


def test_retriever_modes_constant():
    assert HybridRetriever.MODES == ("vector", "bm25", "hybrid")
