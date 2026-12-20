# 设计取舍（`multimodal-rag-tiktok-live`）

> 本文件回答「**为什么这么做，而不是另一种做法**」。指标数据见 [EVALUATION.md](EVALUATION.md)，
> 面向 PM 的科普见 [RAG-FOR-PM.md](RAG-FOR-PM.md)。

---

## 0. 设计目标与非目标

**目标**：用 LangChain 搭一条**可评测、可解释、可交付**的 RAG 链路，并演示「中文问 → 英文证据 → 中文答」。

**非目标**（明确不做，避免过度工程）：Docker、前端 UI、多轮对话、本地 rerank 模型权重、LangSmith。

---

## 1. 为什么用 RRF 融合，而不是加权求和分数

**问题**：向量召回给的是「向量距离」，BM25 给的是「词频分」，两者**量纲完全不同**，
直接相加（或加权相加）等于把「米」和「公斤」加在一起——权重怎么调都是拍脑袋。

**RRF（Reciprocal Rank Fusion）** 的做法：

```
score(d) = Σ_channel  1 / (k + rank_channel(d))        # k=60
```

**只用名次，不用分数**。好处：

- **对量纲免疫**：不管两通道的分数是什么形态（距离/概率/词频），只要各自能排名，就能融合；
- **无需归一化、无需调权重**：少一个超参，少一个过拟合点；
- **天然奖励「多通道都出现」**：在两个榜单都靠前的候选，RRF 分数自然更高。

**代价（必须承认）**：正因为只看名次，**一个「弱通道」的噪声名次，与一个「强通道」的有效名次完全等权**。
本项目的跨语言场景就撞上了这个代价——详见 [EVALUATION.md 第 3 节](EVALUATION.md#3-诚实记录rrf-在跨语言上的代价)。
**这是选型时明知、实测中坐实的取舍，不是实现 Bug。**

---

## 2. 为什么剔除「爬虫索引文件」（`RAG_EXCLUDE_INDEX_DOCS`）

`knowledge/` 里有 15 个 markdown，其中 2 个是爬虫产物：

| 文件 | 内容 | 是否含政策正文 |
|---|---|---|
| `cg_posts_index.md` | 帖子索引表 | ❌ |
| `overview_child_links.md` | 链接清单 | ❌ |

它们**没有政策正文**，却是**全库唯一含中文的文本**。于是出现一个隐蔽故障：

> 中文提问时，**BM25 把它们顶到前二名**，挤掉真实证据（如 `web_tiktok_live_faq_full.md::0002` 里的 `1,000 followers`）。

**修复方式**：新增开关 `RAG_EXCLUDE_INDEX_DOCS`（默认 `1`），把它们**剔出检索语料**。

**关键设计决定**：

- **只剔检索、不删文件**：文件仍留在 `knowledge/` 里（它们是语料来源的凭证）；设 `RAG_EXCLUDE_INDEX_DOCS=0` 即可重新纳入检索。
- **默认开启**：因为默认行为应该是「正确」的；要研究索引文件本身，显式关掉开关。
- **通过 metadata 标记而非文件名硬编码扩散**：`chunking.py` 里 `INDEX_DOCS` 常量集中一处，块上打 `doc_kind=index`（`doc_kind=index` 的块数可在 `corpus_stats` 的 `index_chunk_count` 看到）。

**效果**：重建索引后 **15 → 13 文件、303 → 292 块、索引块 11 → 0**；中文提问恢复正常引用。

---

## 3. 为什么把 Embeddings 做成「可插拔」

LangChain 的 `Embeddings` 抽象类只要求两个方法：

```python
embed_documents(list[str]) -> list[list[float]]   # 批量：建库时
embed_query(str)           -> list[float]         # 单条：提问时
```

上层零件（Chroma、检索器、RRF、评测）**只调这两个方法**。于是写成同一接口的两个实现：

| 实现 | 用途 | 特性 |
|---|---|---|
| `build_dashscope_embeddings()` | 生产 / 评测 | 真实语义，走 `text-embedding-v4` |
| `FakeEmbeddings` | pytest | 确定性假向量，**0 网络、0 额度、毫秒级** |

**收益**：整条管线**离线可测**——156 项单测数秒跑完、不打网络、不需要 Key。
这是能放心改 `retrieve.py` 而不怕改坏的前提。

**隐形的契约（抽象类不管，必须人工保证）**：

> `embed_query` 与 `embed_documents` 必须**同模型、同维度**。
> 否则文档向量与查询向量不在同一空间，相似度是**纯噪声**。
> 「接口一致 ≠ 语义一致」——这是 RAG 效果差最常见的隐藏原因。

### 两个百炼必知参数（写在 `embeddings.py`）

| 参数 | 为什么 |
|---|---|
| `check_embedding_ctx_length=False` | LangChain 默认先用 tiktoken 把文本编成 token id 数组，**百炼不认**，必须关掉 |
| `chunk_size=10` | 百炼 `text-embedding-v4` **单次请求最多 10 条**，LangChain 据此自动分批 |

---

## 4. 为什么 hybrid 保留 `vector` 退路

实测证明 **hybrid 在跨语言上不如纯向量**（0.8571 < 0.9286）。因此：

- `Retriever.MODES = ("vector", "bm25", "hybrid")`，`ask --mode vector` 随时可切换；
- CLI / HTTP / notebook 全部支持按需选模式；
- **不把 hybrid 设成唯一路径**——把「哪个模式更好」交给数据和场景决定，而不是写死。

> 这是「**框架应该暴露选择，而不是替用户做死决定**」的体现。

---

## 5. 为什么只有两个 HTTP 端点

`api.py` 只暴露 `POST /retrieve` 与 `POST /answer`（加 `GET /healthz`）。

**理由**：教学型 demo 的重点是**链路本身**；`ingest`（建库）与 `eval`（评测）是**一次性动作**，
留在 CLI 更合适。把它们塞进 HTTP 会迫使你考虑任务队列、进度回传、并发写索引——这些与教学目标无关，
只会稀释重点。

**`/retrieve` 与 `/answer` 分开** 是有意的：

- `/retrieve` 只召回 → 用来单独观察「**检索本身**好不好」（返回名次、分数、命中通道）；
- `/answer` 走完整链路 → 用来观察「**端到端**」效果。

分开才能回答「答错了，是检索的锅还是生成的锅」。

`/answer` 内部由一张显式编排图驱动（见第 6 节）；`/retrieve` 不经过图——它只做召回。

---

## 6. 编排层：为什么用 LangGraph「薄图」，而不是继续堆过程式代码

链路本身很短（`retrieve → answer →（缺口?）记账`），过去一直**过程式地写**：
`Pipeline.ask` 里两行调用，Type-3 的分支则写在调用方（`api.py`）里。

**问题**：分支一旦散落在调用方，「链路长什么样」就没有**单一事实来源**——
以后想加 query 改写、rerank、多轮、人工确认，每加一个都要在 CLI / API / 评测三处各改一遍。

**做法**：新增 `liverag/graph.py`，用 LangGraph `StateGraph` 把现有**纯函数**编成一张显式图：

```
START → retrieve → answer ─(status==in_scope_gap?)→ judge ─(answerable?)→ record_gap → END
                          │                              └(answerable=True)─────────► END
                          └(其他状态)───────────────────────────────────────────────► END
```

**几条刻意的取舍**：

- **薄图，不动纯函数**：每个节点只是「调一次现有函数 + 返回增量 dict」。
  `chunking / retrieve / generate / gaps` 一行未改，它们的单测因此**完全不受影响**。
- **路由判据沿用哨兵、零成本**：`answer` 之后是否走缺口支，直接读哨兵解析出的 `status`，
  **不额外调用 LLM**。
- **阶段 2 的裁判「只在缺口态才跑」**：哨兵已给出 `in_scope_gap`，若每条提问都再跑一次
  可答性裁判，就是**重复计费**。所以裁判节点**只挂在缺口分支上**；且它的结论是「否决项」——
  判 `answerable=True`（其实答得上）就**不记账**，避免把哨兵误报写进台账；
  裁判不可用（返回 `None`）则**保守地按哨兵结论记账**，不丢真实缺口。
- **图目前只被 HTTP `/answer` 消费**：CLI 的 `ask` 与 `Pipeline.ask` 仍是线性链（零回归面），
  属**渐进迁移**。
- **阶段 3（未做）**：`compile(checkpointer=…)` + `interrupt`，做「人工确认草稿答案后回联」。

**代价与收益**：代价是多一层抽象 + 一个依赖（`langgraph`）；
收益是链路有了单一事实来源（加节点只动一处），且可对「编排」单独写**离线测试**
（`tests/test_graph.py` 注入假的 retrieve / answer / record / judge 驱动，0 网络）。

---

## 7. 配置与密钥的取舍

见 [README.md 第 3 节](README.md#3-配置一份根-env前缀隔离)。核心三条：

1. **密钥只放一处**（仓库根 `.env`），代码**逐级向上查找并合并**所有 `.env`（近的覆盖远的）；
2. **命名空间隔离**（`QWEN_*` / `DEEPSEEK_*` / `RAG_*`），**绝不复用同名变量**；
3. **不写 `os.environ`**，所有值显式传参——避免跨模块的隐性污染。

**为什么向量化与对话共用 `QWEN_API_KEY`？** 因为二者**就是同一站点、同一把凭据**（DashScope 国际站）。
共用可以在**物理上**排除「Key 与国际站/中国站错配 → 401」这类故障——同一份配置不可能配出两个站点。

---

## 8. 裁判实现踩过的两个坑

### 8.1 `with_retry()` 之后不能再 `with_structured_output()`

`model.with_retry()` 返回的是 `RunnableRetry`，它**没有** `with_structured_output()` 这些**模型级**能力。
正确顺序是**先拿结构化、再套重试**：

```python
structured = base.with_structured_output(Schema, method="json_mode") \
                 .with_retry(stop_after_attempt=3)
```

### 8.2 DeepSeek `json_mode` 要求提示词里出现 "json"

`response_format={"type":"json_object"}` 会校验提示词是否含 `json` 字样，
否则报 `400 Prompt must contain the word 'json'`。两个裁判提示词都已显式加入「只输出一个 JSON 对象…」。

### 8.3 为什么裁判入口返回「闭包」而不是裸 Runnable

调用方（`evalkit`）只关心「给我问题/答案/资料，还我一个判定」，
不该知道裁判内部是 LangChain Runnable、也不该自己拼 system/user 消息。
把 Runnable 收进闭包，形成**稳定的应用层签名** `fn(question, answer, hits)`——
换裁判实现（换模型、换提示词）不影响调用方。

### 8.4 第三个裁判（answerability）为什么单独一个工厂

`build_judges()` 返回 `(faithfulness, citation)`，两者签名都是
`fn(question, answer, hits)`——必须吃「答案」。而 `answerability` 的签名是
**`fn(question, hits)`，不吃答案**：它要在**生成之前**判断「仅凭这些资料能不能完整回答」。
签名不同，硬塞进同一个工厂只会让调用方拿到一个「参数含义随函数而变」的怪对象，
所以单开 `build_answerability_judge()`。这条裁判只服务于缺口复核（见第 10 节）。

---

## 9. 无答案哨兵协议：为什么不让模型自由说「我不知道」

**问题**：RAG 最容易出错的地方，不是「答错」，而是**「不知道却硬答」**。
而「不知道」其实分两种，后端处理完全不同：

| 情形 | 用户视角 | 后端应该做什么 |
|---|---|---|
| **Type-2：超出知识库范围** | 问的根本不是 TikTok LIVE | 什么都不用做，只是没内容 |
| **Type-3：范围内但资料暂缺** | 问的是 TikTok LIVE，但库里没写 | **记为缺口**，提醒维护者补料，将来回联 |

**如果只让模型自由说「我不知道/资料里没有」**，这两种情形在文本上无法稳定区分——
你没法用字符串判断「它到底是越界了，还是我们缺料了」。

**做法**：要求模型在资料不足时**只输出一条固定格式的哨兵回执**：

```
[[NO_ANSWER]]
SCOPE: out_of_scope | in_scope
REASON: 一句话理由
```

- 出现哨兵 → 解析出 `scope`，分流出 `out_of_scope`（Type-2）或 `in_scope_gap`（Type-3）；
- 没有哨兵 → 正常作答，走 citation 提取；
- **解析兜底取向**：哨兵出现但 `SCOPE` 缺失或无法识别时，**默认按 `in_scope` 处理**——
  宁可多记一条缺口（维护者多看一眼），也不要漏掉一条真实缺口（用户永远收不到答复）。
- 另一个独立信号：**hits 为空** → `no_evidence`（这是索引异常，与「答不上来」无关）。

**为什么用哨兵而不是 `with_structured_output`？** 因为生成层同时要产出「正常答案」，
两条路径共用一个提示词；结构化输出会把正常答案也硬塞进 schema，得不偿失。
哨兵协议让「正常作答」保持自由文本，只在「答不上来」这一支要求格式——**成本只加在少数情形上**。

---

## 10. 缺口闭环：Type-3 从「记下来」到「能答了」

用户对 Type-3 的诉求是完整闭环：**前端承诺 → 记录 → 提醒维护者 → 复核 → 回联**。
`gaps.py` 一一对应：

```
前端话术：知识库暂时无法回答，丰富后会主动联系你
   │
   ├─① record_gap()      把 问题原文 / 提出时间 / 模式 / 理由 / 弱证据 写进台账（JSONL）
   │                      同题在 open 状态时只 asked_count+1，不重复刷屏
   ▼
   ├─② maintainer_digest() 生成维护者待办（Markdown）：未闭环几条、问题、首次/最近提出、
   │                      次数、理由、弱证据前 3 条 —— 提醒「把资料补进 knowledge/」
   ▼
   ├─③ review_gaps()     补料后，对每条缺口重跑：retrieve → answerability 裁判
   │                      可完整回答 → 标记 resolved + 生成 draft_answer
   ▼
   └─④ 回联提问者（预留）：台账里 asker 字段 + 步骤③的草稿答案已就位，
                          但「发布后记住提问者身份并主动通知」依赖真实用户体系，本轮不做
```

**几个刻意的取舍**：

- **JSONL 而不是 SQLite/CSV**：一行一条记录、**append-only**、能 `git diff` 看当日新增、
  **零额外依赖**。教学 demo 的缺口量级不值得引数据库。
- **去重靠「同题 open 时累加次数」**：同一个问题被问 10 次，维护者只看到 1 条待办 + `asked_count=10`，
  但最后一条 `last_asked_at` 会刷新——**热度可见、噪音可控**。
- **`review_gaps()` 的三个依赖可注入**（`retrieve` / `judge` / `answer`）：
  真实跑用 DashScope/DeepSeek，单测注入假对象，**离线可测**，不打网络、不烧额度。
- **裁判不吃答案**（见 8.4）：复核判的是「现在的资料够不够答」，不是「某个答案对不对」。
  所以传入的是**问题 + 当前召回**，绝不含草稿答案——否则裁判会被草稿带着走。

**交付物**：台账文件 `evals/knowledge_gaps.jsonl` 是 **append-only** 的记录文件，
**已包含一次演示运行（notebook 第 7 节题库遍历）累积的缺口条目**；
若需回到空白初始态，清空该文件即可（`python -m liverag gaps --ensure` 会在缺失时重建）。
题库 `evals/question_bank.*` 给出 3 类 × 5 题。

---

## 11. 明确不做的（以及为什么）

| 不做 | 理由 |
|---|---|
| Docker | 教学 demo 单机跑，容器化只增加维护成本 |
| 前端 UI | 链路正确性是重点；notebook + CLI + HTTP 已足够观察 |
| 多轮对话 | 单轮先跑通、先可评测；多轮的实现路径已确认（见 [RAG-FOR-PM.md](RAG-FOR-PM.md)），是独立增量 |
| 本地 rerank 模型权重 | 判据未触发（第 4 节）且会**下载几个 G**；备用 `qwen3-rerank` 是纯 HTTP、零下载 |
| LangSmith | 外部托管服务，与「不打无谓网络」的离线可测原则相悖 |
