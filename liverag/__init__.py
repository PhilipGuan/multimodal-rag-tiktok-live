"""liverag —— TikTok LIVE 知识库 RAG 实验包（教学型 demo）。

模块分工（一条链路的六个环节）：
    config      配置与密钥（全仓库唯一一份根 .env，前缀命名空间隔离）
    embeddings  向量化后端（DashScope text-embedding-v4 / 测试用确定性假向量）
    chunking    语料加载与定长切块（把 YAML front-matter 提升为 metadata）
    store       Chroma 持久化向量库
    retrieve    向量召回 + BM25 召回 → RRF 融合
    generate    拼上下文 → 让 LLM 带引用作答
    judge       LLM 裁判：忠实度（faithfulness）与引用正确性（citation）
    api         FastAPI 两个端点
    cli         ingest / ask / serve / eval 四个子命令
"""

__version__ = "1.0.0"
