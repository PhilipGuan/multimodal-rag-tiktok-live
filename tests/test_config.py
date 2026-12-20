"""配置层单测：.env 解析、多级合并优先级、脱敏、站点判定、开关解析。

这些测试**不联网**，但会读取仓库真实存在的根 .env（只读，不做任何修改）。
"""

from __future__ import annotations

from pathlib import Path

from liverag.config import (
    _PROVIDERS,
    _RAG_DEFAULTS,
    Settings,
    find_env_files,
    load_env_chain,
    mask,
    package_root,
    parse_env_file,
    project_root,
)


# --------------------------------------------------------------------------- #
def test_parse_env_file_skips_comments_and_quotes(tmp_path):
    f = tmp_path / ".env"
    f.write_text(
        "# comment\n"
        "\n"
        "A=1\n"
        "B = \"quoted\"\n"
        "C=`backtick`\n"
        "EMPTY=\n"
        "D=has=equals\n",
        encoding="utf-8",
    )
    parsed = parse_env_file(f)
    assert parsed["A"] == ("1", 3)
    assert parsed["B"][0] == "quoted"
    assert parsed["C"][0] == "backtick"
    assert "EMPTY" not in parsed  # 空值不覆盖
    assert parsed["D"][0] == "has=equals"


def test_load_env_chain_near_overrides_far(tmp_path):
    (tmp_path / ".env").write_text("K=far\nONLY_FAR=1\n", encoding="utf-8")
    child = tmp_path / "a" / "b"
    child.mkdir(parents=True)
    (child / ".env").write_text("K=near\n", encoding="utf-8")

    merged, files = load_env_chain(child)
    assert merged["K"][0] == "near"  # 近的覆盖远的
    assert merged["ONLY_FAR"][0] == "1"  # 远的独有键仍保留
    assert files[0] == child / ".env"  # 返回顺序为「近 → 远」


def test_find_env_files_returns_list_near_to_far():
    files = find_env_files(project_root())
    assert files, "仓库根应至少存在一份 .env（或由上层目录提供）"


# --------------------------------------------------------------------------- #
def test_mask_hides_secrets():
    assert mask("") == "（未填写）"
    assert mask("你的KEY") == "（占位符未替换）"
    assert mask("short") == "***"
    # 只保留协议前缀与末尾 4 位指纹，中间一律 ***：不暴露密钥正文
    assert mask("sk-1234567890abcdef") == "sk-***cdef"
    assert mask("sk-ws-ABCDEFGH1234wxyz") == "sk-ws-***wxyz"
    assert "1234567890abcd" not in mask("sk-1234567890abcdef")


# --------------------------------------------------------------------------- #
def test_providers_and_defaults_shape():
    assert {"deepseek", "qwen"} <= set(_PROVIDERS)
    # qwen 默认必须指向**国际站**（与「仅用国际站 Key」的约定一致）
    assert "dashscope-intl.aliyuncs.com" in _PROVIDERS["qwen"][3]
    # 向量模型的「模型名 / 维度」与 embed_dashscope.py、.env.example 同名（QWEN_EMBEDDING_*），
    # 与对话模型 QWEN_MODEL 分开，避免互相覆盖
    assert _RAG_DEFAULTS["QWEN_EMBEDDING_MODEL"] == "text-embedding-v4"
    assert _RAG_DEFAULTS["QWEN_EMBEDDING_DIMENSIONS"] == "1024"
    assert _RAG_DEFAULTS["RAG_EXCLUDE_INDEX_DOCS"] == "1"


# --------------------------------------------------------------------------- #
def test_settings_load_parses_exclude_index_docs(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDINGS_BACKEND", "fake")
    monkeypatch.setenv("RAG_EXCLUDE_INDEX_DOCS", "0")
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    s = Settings.load(require_llm_key=False)
    assert s.exclude_index_docs is False
    assert s.embeddings_backend == "fake"


def test_settings_default_exclude_index_docs_is_true(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDINGS_BACKEND", "fake")
    monkeypatch.delenv("RAG_EXCLUDE_INDEX_DOCS", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    s = Settings.load(require_llm_key=False)
    assert s.exclude_index_docs is True


def test_dashscope_site_detects_intl_and_cn(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDINGS_BACKEND", "fake")
    monkeypatch.setenv("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    assert "国际站" in Settings.load(require_llm_key=False).dashscope_site()

    monkeypatch.setenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    assert "中国站" in Settings.load(require_llm_key=False).dashscope_site()


def test_settings_origin_tracks_env_file(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDINGS_BACKEND", "fake")
    s = Settings.load(require_llm_key=False)
    # LLM_PROVIDER 来自系统环境变量或 .env，来源必须被记录（不可为空）
    assert "LLM_PROVIDER" in s.origin
    assert s.origin["LLM_PROVIDER"] != ""


def test_package_and_project_root_paths():
    assert (package_root() / "config.py").is_file()
    assert package_root().name == "liverag"
    assert project_root() == package_root().parent
    assert (project_root() / "liverag" / "config.py").is_file()
