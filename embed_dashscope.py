"""阿里云百炼（DashScope，**国际站**）text-embedding-v4 调用样例 —— 自包含、可直接运行。

=============================================================================
密钥放哪里（一句话答案）
=============================================================================
    在本项目目录下复制一份 .env（模板见 .env.example），填上：
        QWEN_API_KEY=<你的国际站 Key>

    为什么要放到 .env 而不是写进代码？
      · 密钥与代码分离，.env 已被 .gitignore 忽略，绝不会误提交。
      · 本项目的「生成」环节用 DeepSeek、向量化用 DashScope，二者**共用同一个 .env**；
        一份文件管全部密钥，避免「一个项目两处密钥」必然漂移。
      · 本脚本会在脚本所在目录**逐级向上**查找 .env 并**合并**（近的覆盖远的），
        所以无论你把 .env 放在项目目录还是某个上层目录都能读到。

用法
----
    python embed_dashscope.py --check     # 只打印「读到了什么、来自哪个文件第几行」，不发请求
    python embed_dashscope.py             # LangChain 写法（项目主线）
    python embed_dashscope.py --raw       # 原生 openai SDK 写法（对照，两者等价）

依赖：langchain-openai、openai、numpy（见 requirements.txt）

=============================================================================
变量清单与「互不干扰」设计
=============================================================================
三个调用方各自独立命名空间，彼此不读对方的变量：

| 用途              | 变量                                                        |
|-------------------|-------------------------------------------------------------|
| 生成 / 对话(DeepSeek) | DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL       |
| 生成 / 对话(Qwen备选) | QWEN_API_KEY / QWEN_BASE_URL / QWEN_MODEL                   |
| 向量化(本任务)        | QWEN_API_KEY / QWEN_BASE_URL / QWEN_EMBEDDING_MODEL         |
|                   | QWEN_EMBEDDING_DIMENSIONS                                   |

· `QWEN_API_KEY` 与 `QWEN_BASE_URL` 由「对话」和「向量化」**故意共用**：它们本就是同一个
  站点的同一把凭据，共用一个变量 = 物理上不可能出现「Key 与站点不一致」这种 401。
· `QWEN_MODEL`（对话模型）与 `QWEN_EMBEDDING_MODEL`（向量模型）**必须分开**，否则会互相覆盖。
· 本脚本**不写 os.environ**、**不改全局环境变量**，所有参数显式传参；
  因此它和项目里任何其他 LLM 调用都不会通过环境变量互相污染。

=============================================================================
关键参数速查（阿里云官方文档，2026-11）
=============================================================================
| 项目            | 值                                                             |
|-----------------|----------------------------------------------------------------|
| 接口            | POST {base_url}/embeddings（OpenAI 兼容）                       |
| base_url(国际站) | https://dashscope-intl.aliyuncs.com/compatible-mode/v1          |
| base_url(中国站) | https://dashscope.aliyuncs.com/compatible-mode/v1               |
| model           | text-embedding-v4（Qwen3-Embedding 系列）                       |
| dimensions      | 2048 / 1536 / 1024(默认) / 768 / 512 / 256 / 128 / 64           |
| 每批最大行数    | 10                                                             |
| 单行最大 token  | 8192                                                           |
| 支持语种        | 中文、英语等 100+ 语种 —— 可做「中文提问 → 英文语料」的跨语言检索 |

两个必知坑
----------
1. **Key 与站点必须同源**：国际站 Key（modelstudio.console.alibabacloud.com）只能配
   `dashscope-intl`；配成中国站 `dashscope` 会返回 401 invalid_api_key。
2. **`check_embedding_ctx_length=False` 必填**：LangChain 的 OpenAIEmbeddings 默认会先用
   tiktoken 把文本编码成 token id 数组再发送，而百炼只接受「字符串/字符串列表」。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# 一、读配置：逐级向上合并所有 .env（近的覆盖远的），且系统环境变量优先级最高
# --------------------------------------------------------------------------- #

DEFAULTS = {
    "QWEN_BASE_URL": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "QWEN_EMBEDDING_MODEL": "text-embedding-v4",
    "QWEN_EMBEDDING_DIMENSIONS": "1024",
}

INTL_HOST = "dashscope-intl.aliyuncs.com"
CN_HOST = "dashscope.aliyuncs.com"


def _parse_env_file(path: Path) -> dict[str, tuple[str, int]]:
    """最小解析 `KEY=VALUE`：跳过空行/注释，剥掉值两侧的引号与反引号。"""
    out: dict[str, tuple[str, int]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("\"'`").strip()
        if key and value:  # 空值（如尚未填写的 QWEN_API_KEY=）不作为有效配置
            out[key] = (value, lineno)
    return out


def load_env_chain(start: Path | None = None) -> tuple[dict[str, tuple[str, int]], list[Path]]:
    """从脚本所在目录逐级向上收集所有 .env，按「远 → 近」合并（近的覆盖远的）。

    返回 (合并后的配置, 命中的文件列表)。不写入 os.environ。
    """
    here = (start or Path(__file__).resolve().parent).resolve()
    found = [p / ".env" for p in [here, *here.parents] if (p / ".env").is_file()]

    merged: dict[str, tuple[str, int]] = {}
    for env_file in reversed(found):  # 远 → 近
        merged.update(_parse_env_file(env_file))
    return merged, found


class Settings:
    """解析后的最终配置，并记录每个值的来源（便于 --check 与排错）。"""

    def __init__(self, start: Path | None = None, *, require_key: bool = True) -> None:
        self.file_values, self.files = load_env_chain(start)
        self.origin: dict[str, str] = {}
        self._resolved: dict[str, str] = {}

        for name, default in DEFAULTS.items():
            self._resolve(name, default=default, required=False)
        self._resolve("QWEN_API_KEY", default="", required=require_key)

    def _resolve(self, name: str, *, default: str, required: bool) -> str:
        if os.environ.get(name):                       # ① 系统环境变量优先级最高
            self._resolved[name] = os.environ[name].strip()
            self.origin[name] = "环境变量"
        elif name in self.file_values:                 # ② .env 文件（近的优先）
            value, lineno = self.file_values[name]
            self._resolved[name] = value
            hit = next(f for f in reversed(self.files) if f in self._owner_files(name))
            self.origin[name] = f"{hit}:{lineno}"
        else:                                          # ③ 默认值
            self._resolved[name] = default
            self.origin[name] = "默认值"

        if required:
            value = self._resolved[name]
            if not value or value.startswith("你的") or value.startswith("sk-你的"):
                self._die(name)
        return self._resolved[name]

    def _owner_files(self, name: str) -> list[Path]:
        return [f for f in self.files if name in _parse_env_file(f)]

    def _target_env_file(self, name: str) -> Path:
        """报错时应当告诉用户去改哪个 .env：优先「已命中该变量的最近文件」→
        最近的 .env → 向上逐级查找 → 最后兜底到脚本上 3 级目录。"""
        origin = self.origin.get(name, "")
        if origin not in ("环境变量", "默认值") and ":" in origin:
            return Path(origin.rsplit(":", 1)[0])          # 占位符所在的那个文件
        if self.files:
            return self.files[0]                            # 最近的 .env
        here = Path(__file__).resolve().parent
        for p in here.parents:                              # 兜底：向上找任意 .env
            if (p / ".env").is_file():
                return p / ".env"
        return here.parents[2] / ".env"                     # 最后兜底：脚本上 3 级目录下的 .env

    def _die(self, name: str) -> None:
        env = self._target_env_file(name)
        print(
            f"[错误] 没读到有效的 {name}。\n"
            f"       请打开：{env}\n"
            f"       把这一行改成：{name}=<你的国际站 Key>\n"
            f"       （国际站 Key 从 https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/ 申请）",
            file=sys.stderr,
        )
        raise SystemExit(2)

    # —— 只读访问 ——
    @property
    def api_key(self) -> str:
        return self._resolved["QWEN_API_KEY"]

    @property
    def base_url(self) -> str:
        return self._resolved["QWEN_BASE_URL"].rstrip("/")

    @property
    def model(self) -> str:
        return self._resolved["QWEN_EMBEDDING_MODEL"]

    @property
    def dimensions(self) -> int:
        return int(self._resolved["QWEN_EMBEDDING_DIMENSIONS"])

    def masked_key(self) -> str:
        key = self.api_key
        if not key or key.startswith("你的"):
            return "（未填写）"
        return f"{key[:6]}...{key[-4:]}" if len(key) > 12 else "***"

    def check_origin(self) -> str:
        """站点一致性自检 —— 国际站 Key 配中国站域名是最高频的 401 原因。"""
        if INTL_HOST in self.base_url:
            return f"✅ 国际站（{INTL_HOST}）"
        if CN_HOST in self.base_url:
            return f"⚠️  中国站（{CN_HOST}）——若你的 Key 是国际站，这里必须改成 {INTL_HOST}"
        return f"⚠️  非 DashScope 域名：{self.base_url}"


# --------------------------------------------------------------------------- #
# 二、LangChain 写法（项目主线）：OpenAIEmbeddings
# --------------------------------------------------------------------------- #

def build_embedder(settings: Settings):
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.model,
        api_key=settings.api_key,          # 显式传参：避免误读 OPENAI_API_KEY 等环境变量
        base_url=settings.base_url,        # 显式传参：避免误读 OPENAI_BASE_URL
        dimensions=settings.dimensions,
        check_embedding_ctx_length=False,  # 百炼必填，见文件头「坑 2」
        chunk_size=10,                     # 百炼每批最多 10 行，LangChain 会自动分批
        max_retries=3,
    )


# --------------------------------------------------------------------------- #
# 三、原生 openai SDK 写法（对照用，二者等价）
# --------------------------------------------------------------------------- #

def embed_with_raw_sdk(texts: list[str], settings: Settings) -> list[list[float]]:
    """与上面完全等价的裸调用：走 POST {base_url}/embeddings。"""
    from openai import OpenAI

    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)
    resp = client.embeddings.create(
        model=settings.model,
        input=texts,                        # 每批最多 10 条
        dimensions=settings.dimensions,     # 仅 text-embedding-v3 / v4 支持
        encoding_format="float",
    )
    return [item.embedding for item in resp.data]


# --------------------------------------------------------------------------- #
# 四、验证：维度、批量、跨语言语义相似度
# --------------------------------------------------------------------------- #

# 语料取自本项目的 knowledge/（英文），提问用中文 —— 直接验证「多语言输入」是否可用
DOCS_EN = [
    "TikTok LIVE allows viewers and creators to interact in real time with effects, "
    "multi-guest hosting, moderation and LIVE Gifts.",
    "You must be at least 18 years old to go LIVE, and have 1,000 followers to go LIVE.",
    "To send or receive Gifts during a LIVE you must be at least 18 years old (or 19 in South Korea).",
    "You can report a creator by tapping Share and selecting Report during the LIVE.",
    "We are committed to keeping our community safe from harassment and hate speech.",
]

QUERY_ZH = "多少粉丝才能开直播？开播的年龄限制是多少？"


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def print_check(settings: Settings) -> None:
    print("=" * 74)
    print("配置自检（--check，不发起任何网络请求）")
    print("=" * 74)
    print(f"命中的 .env 文件（远 → 近）: {[str(f) for f in settings.files] or '（无）'}")
    print()
    for name in ["QWEN_API_KEY", "QWEN_BASE_URL", "QWEN_EMBEDDING_MODEL", "QWEN_EMBEDDING_DIMENSIONS"]:
        shown = settings.masked_key() if name == "QWEN_API_KEY" else settings._resolved[name]
        print(f"  {name:<28} = {shown:<62} ← {settings.origin[name]}")
    print()
    print(f"站点自检: {settings.check_origin()}")
    print("=" * 74)


def run_langchain_demo(settings: Settings) -> None:
    embedder = build_embedder(settings)

    print("=" * 74)
    print(f"[配置] model={settings.model} dims={settings.dimensions} "
          f"base_url={settings.base_url} key={settings.masked_key()}")
    print("=" * 74)

    # —— ① 单条查询向量 ——
    q_vec = embedder.embed_query(QUERY_ZH)
    print(f"\n① embed_query  → 得到 {len(q_vec)} 维向量，前 5 个分量：{q_vec[:5]}")

    # —— ② 批量文档向量（5 条 < 10，一趟发完）——
    doc_vecs = embedder.embed_documents(DOCS_EN)
    print(f"② embed_documents → {len(doc_vecs)} 条文档，每条 {len(doc_vecs[0])} 维")

    # —— ③ 多语言输入：中文提问 vs 英文语料，看谁最像 ——
    print(f"\n③ 跨语言语义相似度（中文提问：「{QUERY_ZH}」）")
    ranked = sorted(
        ((cosine(q_vec, v), d) for v, d in zip(doc_vecs, DOCS_EN)),
        key=lambda x: x[0], reverse=True,
    )
    for score, doc in ranked:
        print(f"   {score:.4f}  {doc[:76]}{'...' if len(doc) > 76 else ''}")

    # —— ④ 批量上限验证：12 条 > 10，LangChain 内部会自动拆成 2 批 ——
    many = [f"第 {i} 条用于验证自动分批的测试文本。" for i in range(12)]
    print(f"\n④ 自动分批 → 一次提交 {len(many)} 条（>10），实际向量数：{len(embedder.embed_documents(many))}")


def run_raw_demo(settings: Settings) -> None:
    print("=" * 74)
    print("[原生 openai SDK 写法] 与 LangChain 写法等价")
    print("=" * 74)
    for i, vec in enumerate(embed_with_raw_sdk(DOCS_EN[:2], settings), start=1):
        print(f"  第 {i} 条 → {len(vec)} 维，前 5 个分量：{vec[:5]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="调用阿里云百炼 text-embedding-v4（国际站）")
    parser.add_argument("--check", action="store_true", help="只打印配置来源，不发请求")
    parser.add_argument("--raw", action="store_true", help="改用原生 openai SDK 演示")
    args = parser.parse_args()

    settings = Settings(require_key=not args.check)

    if args.check:
        print_check(settings)
        return 0

    if args.raw:
        run_raw_demo(settings)
    else:
        run_langchain_demo(settings)

    print("\n✅ 调用成功。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
