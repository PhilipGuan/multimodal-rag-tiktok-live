"""配置层：一个仓库一份根 .env，多级向上合并，前缀命名空间隔离。

第一性原理（三条，决定了本文件长什么样）
-------------------------------------------------
1. **密钥只放一处**：全仓库唯一一份密钥台账是 `<仓库根>/.env`。
   向量化与对话**故意共用** `QWEN_API_KEY` / `QWEN_BASE_URL`（同一站点、同一把凭据），
   物理上排除了「Key 与国际站/中国站错配 → 401」这种故障。
2. **参数各有前缀**：本项目自有参数用 `RAG_*`；向量模型的「模型名 / 维度」用 `QWEN_EMBEDDING_*`
   （与 `embed_dashscope.py`、`.env.example` 完全同名）；生成/对话用 `LLM_PROVIDER` + `DEEPSEEK_*` / `QWEN_*`。
   谁读哪几个变量是一一对应的，新增能力只新增前缀，**绝不复用同名变量**，因此互不干扰。
3. **不写 os.environ**：所有值显式传参给 LangChain 客户端，
   避免「A 模块改了全局环境变量、B 模块被污染」这类隐性耦合。
   读取优先级：系统环境变量 > 近的 .env > 远的 .env > 代码默认值。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# --------------------------------------------------------------------------- #
# 路径
# --------------------------------------------------------------------------- #


def package_root() -> Path:
    """liverag 包所在目录。"""
    return Path(__file__).resolve().parent


def project_root() -> Path:
    """项目根目录（即 multimodal-rag-tiktok-live/）。"""
    return package_root().parent


def _display_path(p: str | Path) -> str:
    """把路径显示成相对项目根，避免把本机绝对路径写进日志 / origin / notebook。"""
    try:
        return os.path.relpath(str(p), start=str(project_root()))
    except ValueError:  # 跨盘符等极端情况，退回原样
        return str(p)


# --------------------------------------------------------------------------- #
# .env 多级合并
# --------------------------------------------------------------------------- #


def parse_env_file(path: Path) -> dict[str, tuple[str, int]]:
    """最小解析 `KEY=VALUE`：跳过空行/注释，剥掉值两侧的引号与反引号。"""
    out: dict[str, tuple[str, int]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("\"'`").strip()
        if key and value:  # 空值不覆盖
            out[key] = (value, lineno)
    return out


def find_env_files(start: Path | None = None) -> list[Path]:
    """从 start 起逐级向上收集所有 .env，返回顺序为「近 → 远」。"""
    here = (start or project_root()).resolve()
    return [p / ".env" for p in [here, *here.parents] if (p / ".env").is_file()]


def load_env_chain(start: Path | None = None) -> tuple[dict[str, tuple[str, int]], list[Path]]:
    """合并所有 .env（远 → 近，近的覆盖远的）。返回 (配置, 命中文件列表)。不写 os.environ。"""
    found = find_env_files(start)
    merged: dict[str, tuple[str, int]] = {}
    for env_file in reversed(found):  # 远 → 近
        merged.update(parse_env_file(env_file))
    return merged, found


# --------------------------------------------------------------------------- #
# 供应商表：与 07-sql-agent-langchain 保持同一约定
# --------------------------------------------------------------------------- #

# provider -> (api_key 变量, base_url 变量, model 变量, base_url 默认值, model 默认值)
_PROVIDERS: dict[str, tuple[str, str, str, str, str]] = {
    "deepseek": (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "https://api.deepseek.com/v1",
        "deepseek-v4-flash",
    ),
    "qwen": (
        "QWEN_API_KEY",
        "QWEN_BASE_URL",
        "QWEN_MODEL",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "qwen-plus",
    ),
}

# 本项目自有可调参数的默认值（环境变量名一律 RAG_* 前缀；
# 例外：向量模型的「模型名 / 维度」沿用 QWEN_ 命名空间，与对话模型 QWEN_MODEL 分开，避免互相覆盖）
_RAG_DEFAULTS: dict[str, str] = {
    "RAG_EMBEDDINGS_BACKEND": "dashscope",  # dashscope | fake
    "QWEN_EMBEDDING_MODEL": "text-embedding-v4",
    "QWEN_EMBEDDING_DIMENSIONS": "1024",
    "RAG_FAKE_DIM": "64",
    # 视觉（vision）：用户随问题附带的图片，先由 VLM 转成结构化洞察文本，再并入下游文本链路。
    # backend 可选 dashscope(qwen3-vl-plus) | fake（离线测试）；模型名沿用 QWEN_ 命名空间，
    # 与对话模型 QWEN_MODEL、向量模型 QWEN_EMBEDDING_MODEL 互不覆盖。
    "RAG_VISION_BACKEND": "dashscope",
    "QWEN_VL_MODEL": "qwen3-vl-plus",
    "RAG_CHUNK_SIZE": "800",
    "RAG_CHUNK_OVERLAP": "100",
    "RAG_VECTOR_TOP_K": "20",
    "RAG_BM25_TOP_K": "20",
    "RAG_RRF_K": "60",
    "RAG_FINAL_TOP_K": "5",
    "RAG_KNOWLEDGE_DIR": "knowledge",
    "RAG_INDEX_DIR": "index_cache/chroma",
    # 知识库缺口台账：Type-3（范围内但暂无资料）问题的 append-only 记录文件。
    # 空白文件随仓库交付；提问时自动追加，维护者据此补料。
    "RAG_GAPS_PATH": "evals/knowledge_gaps.jsonl",
    # 爬虫产物（索引表 / 链接清单）不含政策正文，却是全库唯一含中文的文本：
    # 若不剔除，中文提问时 BM25 会把它们顶到前二名，挤掉真实证据（实测确认）。
    # 默认 1 = 剔除出检索语料（文件本身仍留在 knowledge/ 里，不删）。
    "RAG_EXCLUDE_INDEX_DOCS": "1",
}

INTL_HOST = "dashscope-intl.aliyuncs.com"
CN_HOST = "dashscope.aliyuncs.com"


def mask(value: str) -> str:
    """日志 / CLI / notebook 里展示密钥时一律脱敏。

    **只保留「协议前缀」与「末尾 4 位指纹」，中间一律 `***`**——例如
    `sk-1234…efgh` → `sk-***efgh`，`sk-ws-1234…wxyz` → `sk-ws-***wxyz`。
    这样既能一眼认出「是哪一把 Key」，又保证交付物（notebook / 日志）里
    **只出现末尾 4 位指纹，不出现密钥正文**。
    """
    if not value:
        return "（未填写）"
    if value.startswith("你的") or value.startswith("sk-你的"):
        return "（占位符未替换）"
    if len(value) <= 12:
        return "***"
    # 协议前缀 = 开头连续几段「纯字母」段（sk / ws…），拼回成 `sk-` / `sk-ws-`
    head = ""
    for part in value.split("-")[:-1]:
        if part.isalpha():
            head += part + "-"
        else:
            break
    return f"{head}***{value[-4:]}"


@dataclass
class Settings:
    """运行期配置快照，并记录每个值的来源，便于排错。"""

    # —— 向量化 ——
    embeddings_backend: str
    embedding_model: str
    embedding_dimensions: int
    fake_dim: int
    # —— 视觉（图片理解）——
    vision_backend: str
    vl_model: str
    # —— 生成 / 对话 ——
    llm_provider: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    # —— DashScope 原始凭据（向量化与对话共用同一份） ——
    qwen_api_key: str
    qwen_base_url: str
    # —— 路径 ——
    knowledge_dir: Path
    index_dir: Path
    gaps_path: Path
    # —— 检索参数 ——
    chunk_size: int
    chunk_overlap: int
    vector_top_k: int
    bm25_top_k: int
    rrf_k: int
    final_top_k: int
    exclude_index_docs: bool
    # —— 溯源 ——
    origin: dict[str, str] = field(default_factory=dict)
    env_files: list[Path] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #

    @classmethod
    def load(cls, start: Path | None = None, *, require_llm_key: bool = True) -> "Settings":
        file_values, env_files = load_env_chain(start)

        def resolve(name: str, default: str = "") -> str:
            if os.environ.get(name):  # ① 系统环境变量
                return os.environ[name].strip()
            if name in file_values:  # ② .env（近的已覆盖远的）
                return file_values[name][0]
            return default  # ③ 默认值

        origin: dict[str, str] = {}

        def track(name: str, value: str, default: str) -> str:
            if os.environ.get(name):
                origin[name] = "环境变量"
            elif name in file_values:
                value0, lineno = file_values[name]
                hit = next((f for f in reversed(env_files) if name in parse_env_file(f)), None)
                origin[name] = f"{_display_path(hit)}:{lineno}" if hit else "?.env"
            else:
                origin[name] = "默认值"
            return value

        rag = {k: track(k, resolve(k, v), v) for k, v in _RAG_DEFAULTS.items()}

        provider = resolve("LLM_PROVIDER", "deepseek").lower()
        track("LLM_PROVIDER", provider, "deepseek")
        if provider not in _PROVIDERS:
            raise ValueError(f"LLM_PROVIDER 只能是 {sorted(_PROVIDERS)}，当前为 {provider!r}")
        key_name, url_name, model_name, url_default, model_default = _PROVIDERS[provider]
        llm_key = track(key_name, resolve(key_name), "")
        llm_url = track(url_name, resolve(url_name, url_default), url_default)
        llm_model = track(model_name, resolve(model_name, model_default), model_default)

        # 向量化与对话共用 DashScope 凭据：只要 provider=qwen 就自动复用同一份
        if provider == "qwen":
            qwen_key = llm_key
            qwen_url = llm_url
            origin["QWEN_API_KEY(向量化复用)"] = origin.get(key_name, "?")
        else:
            qwen_key = track("QWEN_API_KEY", resolve("QWEN_API_KEY"), "")
            qwen_url = track(
                "QWEN_BASE_URL",
                resolve("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            )

        root = project_root()
        knowledge_dir = Path(resolve("RAG_KNOWLEDGE_DIR", _RAG_DEFAULTS["RAG_KNOWLEDGE_DIR"]))
        index_dir = Path(resolve("RAG_INDEX_DIR", _RAG_DEFAULTS["RAG_INDEX_DIR"]))
        gaps_path = Path(resolve("RAG_GAPS_PATH", _RAG_DEFAULTS["RAG_GAPS_PATH"]))

        settings = cls(
            embeddings_backend=rag["RAG_EMBEDDINGS_BACKEND"].lower(),
            embedding_model=rag["QWEN_EMBEDDING_MODEL"],
            embedding_dimensions=int(rag["QWEN_EMBEDDING_DIMENSIONS"]),
            fake_dim=int(rag["RAG_FAKE_DIM"]),
            vision_backend=rag["RAG_VISION_BACKEND"].lower(),
            vl_model=rag["QWEN_VL_MODEL"],
            llm_provider=provider,
            llm_api_key=llm_key,
            llm_base_url=llm_url,
            llm_model=llm_model,
            qwen_api_key=qwen_key,
            qwen_base_url=qwen_url,
            knowledge_dir=(root / knowledge_dir) if not knowledge_dir.is_absolute() else knowledge_dir,
            index_dir=(root / index_dir) if not index_dir.is_absolute() else index_dir,
            gaps_path=(root / gaps_path) if not gaps_path.is_absolute() else gaps_path,
            chunk_size=int(rag["RAG_CHUNK_SIZE"]),
            chunk_overlap=int(rag["RAG_CHUNK_OVERLAP"]),
            vector_top_k=int(rag["RAG_VECTOR_TOP_K"]),
            bm25_top_k=int(rag["RAG_BM25_TOP_K"]),
            rrf_k=int(rag["RAG_RRF_K"]),
            final_top_k=int(rag["RAG_FINAL_TOP_K"]),
            exclude_index_docs=bool(int(rag["RAG_EXCLUDE_INDEX_DOCS"])),
            origin=origin,
            env_files=env_files,
        )

        if require_llm_key and settings.embeddings_backend == "dashscope":
            settings.require_dashscope_key()
        if require_llm_key and not llm_key:
            settings.die(key_name, "生成/对话")
        return settings

    # ------------------------------------------------------------------ #
    # 校验与展示
    # ------------------------------------------------------------------ #

    def die(self, name: str, usage: str) -> None:
        target = self._env_target(name)
        raise SystemExit(
            f"[错误] 没读到有效的 {name}（用途：{usage}）。\n"
            f"       请打开：{target}\n"
            f"       把这一行改成：{name}=<你的 Key>\n"
            f"       （DashScope 国际站 Key 申请："
            f"https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/）"
        )

    def _env_target(self, name: str) -> Path:
        origin = self.origin.get(name, "")
        if origin not in ("环境变量", "默认值") and ":" in origin:
            head = origin.split(":", 1)[0]
            if head.endswith(".env"):
                return Path(head)
        if self.env_files:
            return self.env_files[0]
        return project_root().parent.parent.parent / ".env"  # 兜底：仓库根

    def require_dashscope_key(self) -> None:
        value = self.qwen_api_key
        if not value or value.startswith("你的"):
            self.die("QWEN_API_KEY", "向量化 text-embedding-v4")

    def dashscope_site(self) -> str:
        url = self.qwen_base_url
        if INTL_HOST in url:
            return f"国际站（{INTL_HOST}）"
        if CN_HOST in url:
            return f"中国站（{CN_HOST}）⚠️ 与「仅用国际站 Key」不符"
        return f"非 DashScope 域名：{url}"

    def _rel(self, p: str | Path) -> str:
        """把路径显示成相对「项目根」，避免把本机绝对路径写进日志/notebook。"""
        return _display_path(p)

    def summary_lines(self) -> list[str]:
        return [
            f"命中的 .env（远 → 近）: {[self._rel(p) for p in self.env_files] or '（无）'}",
            f"向量化后端          : {self.embeddings_backend}"
            + (f"  model={self.embedding_model}  dims={self.embedding_dimensions}" if self.embeddings_backend == "dashscope" else f"  dims={self.fake_dim}"),
            f"视觉后端            : {self.vision_backend}"
            + (f"  model={self.vl_model}" if self.vision_backend == "dashscope" else "  （离线假件）"),
            f"DashScope 站点      : {self.dashscope_site()}",
            f"DashScope Key       : {mask(self.qwen_api_key)}   ← {self.origin.get('QWEN_API_KEY', '?')}",
            f"生成/对话模型       : provider={self.llm_provider}  model={self.llm_model}  key={mask(self.llm_api_key)}",
            f"切块                : size={self.chunk_size}  overlap={self.chunk_overlap}",
            f"召回                : 向量 top{self.vector_top_k} + BM25 top{self.bm25_top_k}"
            f" → RRF(k={self.rrf_k}) → top{self.final_top_k}",
            f"语料目录            : {self._rel(self.knowledge_dir)}",
            f"索引目录            : {self._rel(self.index_dir)}",
            f"缺口台账            : {self._rel(self.gaps_path)}",
        ]


@lru_cache(maxsize=1)
def get_settings(*, require_llm_key: bool = True) -> Settings:
    """进程内缓存的配置。测试里可用 `get_settings.cache_clear()` 重置。"""
    return Settings.load(require_llm_key=require_llm_key)
