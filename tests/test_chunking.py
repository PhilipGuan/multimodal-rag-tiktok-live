"""切块层单测：front-matter 解析、切块确定性、索引文件剔除、语料指纹。"""

from __future__ import annotations

from liverag.chunking import (
    INDEX_DOCS,
    build_chunks,
    corpus_fingerprint,
    corpus_stats,
    iter_source_docs,
    parse_front_matter,
)

FRONT = (
    "---\n"
    "title: LIVE FAQ\n"
    "page_url: https://example.test/faq\n"
    "category: web_tiktok_live\n"
    "language: en\n"
    "---\n"
    "# LIVE FAQ\n\n## Who can use LIVE\n\nHave 1,000 followers to go LIVE.\n"
)


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
def test_parse_front_matter_extracts_meta_and_body():
    meta, body = parse_front_matter(FRONT)
    assert meta["title"] == "LIVE FAQ"
    assert meta["category"] == "web_tiktok_live"
    assert body.startswith("# LIVE FAQ")
    assert "---" not in body.splitlines()[0]


def test_parse_front_matter_without_block_is_noop():
    meta, body = parse_front_matter("# Title\n\nbody\n")
    assert meta == {}
    assert body.startswith("# Title")


def test_parse_front_matter_broken_yaml_does_not_raise():
    meta, body = parse_front_matter("---\n: : bad: yaml\n---\nbody\n")
    assert meta == {}


# --------------------------------------------------------------------------- #
def test_iter_source_docs_marks_index_files(tmp_path):
    _write(tmp_path, "faq.md", FRONT)
    _write(tmp_path, "cg_posts_index.md", "# index\n\n共发现 17 条候选链接。\n")
    docs = iter_source_docs(tmp_path)
    kinds = {d.metadata["doc_id"]: d.metadata["doc_kind"] for d in docs}
    assert kinds["faq.md"] == "content"
    assert kinds["cg_posts_index.md"] == "index"


def test_iter_source_docs_can_exclude_index_files(tmp_path):
    _write(tmp_path, "faq.md", FRONT)
    for name in INDEX_DOCS:
        _write(tmp_path, name, "# index\n\nbody\n")
    docs = iter_source_docs(tmp_path, exclude_index_docs=True)
    assert {d.metadata["doc_id"] for d in docs} == {"faq.md"}


# --------------------------------------------------------------------------- #
def test_build_chunks_is_deterministic_and_carries_source_metadata(tmp_path):
    # 用一段够长的正文，确保被切成多块，从而能验证「非首块会回溯到所在小节标题」
    long_body = "Have 1,000 followers to go LIVE. " * 40
    doc = FRONT + long_body
    _write(tmp_path, "faq.md", doc)
    a = build_chunks(tmp_path, chunk_size=200, chunk_overlap=20)
    b = build_chunks(tmp_path, chunk_size=200, chunk_overlap=20)
    assert len(a) >= 2
    assert [c.metadata["chunk_id"] for c in a] == [c.metadata["chunk_id"] for c in b]
    assert a[0].metadata["chunk_id"] == "faq.md::0000"
    assert a[0].metadata["title"] == "LIVE FAQ"
    assert a[0].metadata["page_url"] == "https://example.test/faq"
    assert a[0].metadata["chunk_total"] == len(a)
    # 首块从文件开头起，无前置标题；后续块应回溯到 `## Who can use LIVE`
    assert a[0].metadata["heading"] == ""
    assert any(c.metadata["heading"] == "Who can use LIVE" for c in a[1:])


def test_corpus_fingerprint_changes_with_content(tmp_path):
    p = _write(tmp_path, "faq.md", FRONT)
    before = corpus_fingerprint(build_chunks(tmp_path, chunk_size=200, chunk_overlap=20))
    p.write_text(FRONT + "\nExtra sentence that changes the corpus.\n", encoding="utf-8")
    after = corpus_fingerprint(build_chunks(tmp_path, chunk_size=200, chunk_overlap=20))
    assert before != after


def test_corpus_stats_counts_index_chunks(tmp_path):
    _write(tmp_path, "faq.md", FRONT)
    _write(tmp_path, "cg_posts_index.md", "# index\n\n共发现 17 条候选链接。\n")
    stats = corpus_stats(build_chunks(tmp_path, chunk_size=200, chunk_overlap=20))
    assert stats["doc_count"] == 2
    assert stats["index_chunk_count"] >= 1
    assert stats["chunk_count"] - stats["index_chunk_count"] >= 1  # 至少有一块正文
