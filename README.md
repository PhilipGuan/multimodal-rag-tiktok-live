# TikTok LIVE 知识库 RAG · 多模态 LangChain 版（`multimodal-rag-tiktok-live`）

用 LangChain 搭一条**可评测、可交付**的 RAG 链路，语料是 TikTok LIVE 的官方**政策 + FAQ**
（15 个 markdown / 208K / 3492 行，**全英文**），核心演示一件事：

> **中文提问 → 跨语言检索到英文证据 → 用中文作答并给出 `[n]` 引用。**

（唯二含中文的是两个爬虫索引文件，已被排除出检索语料，见第 5 节。）

> 一句话结论：**一条链路六个环节，每个环节都能单独换、单独测、单独解释**。
> 向量化用 `text-embedding-v4`（国际站），生成用 DeepSeek，二者**共用同一份 DashScope 凭据、物理防错配**。

在纯文本链路之上，还叠加了一条**可选的图片理解链路**：用户随问题附一张图，先由 VLM
（`qwen3-vl-plus`）把图「翻译」成**结构化洞察文本**，再并入检索与生成；**不给图时这条链路根本不执行**。
详见 [MULTIMODAL.md](MULTIMODAL.md)。

---

## 1. 这条 RAG 链路长什么样

```
knowledge/*.md
   │  ① 切块 chunking.py      定长切块 + YAML front-matter 提升为 metadata
   ▼
Document[]（每块自带 文件/页面标题/所在小节/page_url）
   │  ② 向量化 embeddings.py  DashScope text-embedding-v4（dimensions=1024）
   ▼
Chroma 落盘 store.py  →  index_cache/chroma/
   │  ③ 召回 retrieve.py
   │     向量 top20  ─┐
   │     BM25  top20  ─┴→ ④ RRF(k=60) 融合 → top5
   ▼
Hit[]（含 chunk_id / 分数 / 命中通道 / 引用标签）
   │  ⑤ 生成 generate.py     拼上下文 → LLM 只依据上下文作答、标注 [n]
   ▼
Answer（text + citations + 用到的 hits + status）
   │  ⑥ 裁判 judge.py        faithfulness（答案是否被证据支持）+ citation（引用是否正确）
   │                          另有 answerability：缺口复核时判「仅凭现有资料能否作答」
   ▼
evals/report*.json
```

**图片理解（可选，仅在有图时启用）**：在 `retrieve` 之前加一个**条件节点** `vision`——
有图才走，无图直接进 `retrieve`（纯文本链路一字不改）：

```
START ─┬─(带图片?)─► vision（VLM 出洞察）─┐
       └─(无图)──────────────────────────┴─► retrieve → answer → …
```

洞察（`{summary, ocr_text, domain_hint, search_terms}`）既**并入检索查询**（增强召回），
又被包装成**一条可引用的证据**（前置为 `[1]`）。详见 [MULTIMODAL.md](MULTIMODAL.md)。

**答不上来时怎么办**：生成层要求模型在「资料不足以回答」时**只输出一条可解析的哨兵回执**
`[[NO_ANSWER]] / SCOPE: out_of_scope|in_scope / REASON: …`，据此把「答不上来」分成两档：

| `status` | 含义 | 前端话术 | 后端动作 |
|---|---|---|---|
| `out_of_scope` | 与知识库范围**完全不相干** | 超出覆盖范围，请换相关问题 | 无 |
| `in_scope_gap` | **属于范围但资料暂缺**（Type-3） | 暂无法回答，丰富后会主动联系 | 写入缺口台账，提醒维护者补料 |
| `no_evidence` | 检索**一条都没召回**（索引异常） | 未找到依据，无法回答 | 无 |

**可插拔的边界**：`Embeddings` 抽象类只要两个方法（`embed_documents` / `embed_query`），
所以真实后端（DashScope）与测试假后端（`FakeEmbeddings`）能互换——
生产/评测打真网络，`pytest` 走假向量（0 网络、0 额度、毫秒级）。上层零件完全不知情。

---

## 2. 目录结构

```
multimodal-rag-tiktok-live/
├── README.md / DESIGN.md / EVALUATION.md / MULTIMODAL.md / RAG-FOR-PM.md
├── RESTART-GUIDE.md / LICENSE
├── requirements.txt / .env.example / .gitignore / pytest.ini
├── rag-lab.ipynb                    ← 演示 notebook（11 节 0–10，已执行并保存输出）
├── embed_dashscope.py               ← 最小冒烟脚本：只验证 text-embedding-v4 是否可调用
├── knowledge/                       ← 语料（tiktok-live/ 政策 + support/ FAQ）
├── index_cache/chroma/              ← 向量库落盘 + index_meta.json（可重建，不入库）
├── liverag/                         ← 包本体（可 import，可 CLI）
│   ├── config.py                    ← 配置与密钥：根 .env 多级向上合并 + 前缀命名空间隔离
│   ├── embeddings.py                ← 向量化后端（dashscope / fake）
│   ├── vision.py                    ← 图片理解后端（dashscope VLM / fake）+ 洞察契约
│   ├── chunking.py                  ← 语料加载 + 切块 + front-matter 解析 + 指纹
│   ├── store.py                     ← Chroma 持久化封装
│   ├── retrieve.py                  ← 向量召回 + BM25 召回 → RRF 融合
│   ├── generate.py                  ← 拼上下文 + 带引用作答 + 无答案哨兵（两档兜底）
│   ├── judge.py                     ← LLM 裁判（faithfulness / citation / answerability）
│   ├── gaps.py                      ← 缺口闭环：记录台账 / 维护者待办 / 可答性复核 / 草稿答案
│   ├── evalkit.py                   ← 评测口径（recall@k / MRR / evidence 命中 / 分组统计 / 多模态增益）
│   ├── pipeline.py                  ← 组装：ingest / load_pipeline / retrieve / ask
│   ├── graph.py                     ← 编排层：LangGraph 薄图（（有图?）vision → retrieve → answer →（缺口?）judge → record_gap）
│   ├── api.py                       ← FastAPI：POST /retrieve、POST /answer、GET /healthz
│   └── cli.py                       ← 命令行：ingest / ask / serve / eval / gaps
├── evals/
│   ├── golden_set.json              ← 40 条冻结评测集（一经冻结不得修改）
│   ├── report.json                  ← E1/E2/E3 三系统指标报告（交付用主报告）
│   ├── report_judge.json            ← hybrid + LLM 裁判报告
│   ├── golden_set_multimodal.json   ← 6 条冻结多模态评测集（含 replay_insight 参考答案）
│   ├── report_multimodal.json       ← 多模态指标报告（纯文本 vs 带图的召回增益）
│   ├── images/                      ← 多模态评测样例图（6 张，内容与 knowledge/ 逐字对应）
│   ├── question_bank.md / .json     ← 三类问题题库（Type-1 可答 / Type-2 越界 / Type-3 缺口）
│   ├── knowledge_gaps.jsonl         ← 缺口台账（append-only，已含演示运行累积的条目）
│   └── run_eval.py                  ← 独立的评测入口（与 CLI eval 等价）
└── tests/                           ← 离线单测（156 项，零网络、零额度）
```

---

## 3. 配置：一份 `.env`，前缀隔离

**在本项目目录下建一份 `.env`**（模板见 [.env.example](.env.example)）即可，例如：

```bash
cp .env.example .env    # 然后按下面填 Key
```

`config.py` 会从项目目录起**逐级向上查找所有 `.env` 并按「远 → 近」合并**（近的覆盖远的），
所以把 `.env` 放在项目目录、还是某个上层目录都能读到——这让本项目既能**独立运行**，
也能作为**子目录**嵌进更大的仓库共用一份密钥。`.env` 已被 `.gitignore` 忽略，请勿提交。

```dotenv
# ① DashScope 站点 + Key（国际站）——「向量化」与「对话」共用同一份
QWEN_API_KEY=sk-你的国际站Key
QWEN_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1

# ② 向量化专用（与对话模型 QWEN_MODEL 分开命名，避免互相覆盖）
QWEN_EMBEDDING_MODEL=text-embedding-v4
QWEN_EMBEDDING_DIMENSIONS=1024

# ③ 生成/对话用
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-你的DeepSeekKey
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-v4-flash

# ④ 图片理解（可选能力）——视觉后端另起前缀，不与对话/向量模型混淆
RAG_VISION_BACKEND=dashscope
QWEN_VL_MODEL=qwen3-vl-plus
```

> **为什么视觉要单独一个模型？** 生成模型默认是 DeepSeek（**不读图**），而「看图」必须由
> 有视觉能力的 VLM 完成。二者**解耦**：VLM 只负责把图翻成洞察文本，下游一切照旧——
> 详见 [MULTIMODAL.md](MULTIMODAL.md)。视觉与向量、对话**共用同一份 DashScope 凭据**（同站同 Key）。

| 命名空间 | 归属 | 谁读 |
|---|---|---|
| `QWEN_API_KEY` / `QWEN_BASE_URL` | DashScope 凭据 | 向量化 + 对话 + 视觉（**故意共用**） |
| `QWEN_EMBEDDING_*` | 向量化参数 | `embeddings.py` |
| `DEEPSEEK_*` / `QWEN_MODEL` | 生成/对话模型 | `generate.py` |
| `QWEN_VL_MODEL` / `RAG_VISION_BACKEND` | 图片理解（视觉） | `vision.py` |
| `RAG_*` | 本项目自有参数 | 切块 / 检索 / 路径 |

**三条第一性原理**（决定了 `config.py` 长什么样）：

1. **密钥只放一处** —— 向量化与对话**故意共用** `QWEN_*`，物理上排除「Key 与国际站/中国站错配 → 401」。
2. **参数各有前缀** —— 谁读哪几个变量一一对应，新增能力只新增前缀，**绝不复用同名变量**。
3. **不写 `os.environ`** —— 所有值显式传参给 LangChain 客户端，避免「A 模块改了全局变量、B 模块被污染」。

> ⚠️ **Key 与站点必须同源**：国际站 Key 配 `dashscope-intl`（默认已是）；配中国站 `dashscope` 会 `401 invalid_api_key`。
> 运行任意子命令都会打印「配置自检」，直接告诉你 **Key 从哪个文件第几行读到、站点是国际站还是中国站**。

---

## 4. 运行方式

需要 Python 3.12。建议建一个本地虚拟环境并装依赖（`requirements.txt` 为最小集合）：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # 按第 3 节填好 Key
```

```bash
# ① 只读配置自检（不建库、不花钱，可先跑）
python -m liverag ingest --check

# ② 建库：语料 → 切块 → 嵌入 → 落盘（真实调用 text-embedding-v4）
python -m liverag ingest

# ③ 提问（中文问、英文证据、中文答，带引用）
python -m liverag ask "多少粉丝才能开直播？开播的年龄限制是多少？" --mode hybrid
python -m liverag ask "How many followers do I need to go LIVE?" --show-context
#    带图提问（可选）：先用 VLM 看图出洞察，再并入检索与生成
python -m liverag ask "这张图里的开播门槛是什么？" --image evals/images/tiktok_live_go_live_requirements.png
#    若判定为 Type-3 缺口（范围内但暂无资料），--capture 会把它写进缺口台账
python -m liverag ask "Diamonds 提现的兑换比例是多少？" --capture

# ④ 起 HTTP 服务（POST /retrieve、POST /answer、GET /healthz）
python -m liverag serve --port 8000

# ⑤ 跑评测矩阵（E1 向量 / E2 BM25 / E3 混合），产 evals/report.json
python -m liverag eval
#    加 LLM 裁判（faithfulness / citation），产 report_judge.json
python -m liverag eval --modes hybrid --judge --judge-limit 40 --out evals/report_judge.json
#    快速冒烟（只跑前 10 条；默认不写文件，不会覆盖正式报告）
python -m liverag eval --limit 10
#    多模态评测：默认离线 replay（0 网络），--image-live 才用真 VLM 读图，产 report_multimodal.json
python -m liverag eval --multimodal
python -m liverag eval --multimodal --image-live

# ⑥ 缺口台账：人读表格（默认）／机器读取（--json）／补料后复核（--review，需要 Key）
python -m liverag gaps --ensure
python -m liverag gaps            # 人读：对齐表格总览（状态 / 次数 / 问题 / 判定原因）
python -m liverag gaps --json     # 机读：输出 {path, total, pending, records}
python -m liverag gaps --review   # 复核：补料后重跑裁判，可答的标 resolved 并生成草稿

# ⑦ 离线单测（156 项，零网络、不需要 Key）
pytest

# ⑧ 演示 notebook（需联网 + 已建库）
jupyter nbconvert --to notebook --execute --inplace rag-lab.ipynb
```

> `--modes` 是空格分隔（`--modes vector bm25 hybrid`），不是逗号。

---

## 5. 实测指标（40 条冻结评测集，覆盖率 100%）

**指标口径**：`recall@5`（top-5 内命中证据即算命中）、`MRR@10`（首个命中的名次倒数）。
证据判定**与切块参数解耦**——评测集里每条问题都带一段从语料**逐字复制**的证据串，召回片段包含它即命中。

| 系统 | recall@5 | MRR@10 | 英文 MRR@5 | 跨语言 recall@5 |
|---|---|---|---|---|
| `vector`（E1 纯语义向量） | **0.975** | **0.8071** | 0.7962 | **0.9286** |
| `bm25`（E2 纯词频） | 0.650 | 0.4927 | 0.7260 | 0.1429 ⚠️ 跨语言等于失明 |
| `hybrid`（E3 向量+BM25→RRF） | 0.950 | 0.8063 | **0.8429** | 0.8571 |

**LLM 裁判**（hybrid，40 条）：`faithfulness = 0.9`、`citation_ok = 0.925`。

### 一个必须诚实记录的发现

**融合不是稳赚。** hybrid 在**英文**上把 MRR 从 0.7962 拉到 0.8429（收益真实）；
但在**跨语言**上从 0.9286 **掉到** 0.8571（是损失）。根因已定位：

> 中文问题里夹带的 ASCII 词（如 `已经用掉的 Coins 还能退款吗？` 的 `Coins`、
> `哪些内容不会被推荐进「For You」信息流？` 的 `For You`）会让 BM25 命中一批
> 「字面沾边、语义无关」的英文片段；RRF 只用名次、且奖励「两通道都出现」，
> 于是这些噪声被抬到前面，把向量本已排第 1 的正确答案挤出 top-5（q30 由 #1 掉到 #6）。

这正是 RRF 的**代价**：只看名次、不看分数强弱，一个「弱通道」的噪声名次与「强通道」的有效名次**等权**。
详见 [EVALUATION.md](EVALUATION.md#3-诚实记录rrf-在跨语言上的代价)。

### Rerank（E4）判据：不触发

判据写在代码里：`recall@5 < 0.85 或 MRR@10 < 0.70` 才实施 rerank。
实测 `recall@5=0.95`、`MRR@10=0.8063`，**两项均达标 → 不实施 E4**（`report.json.rerank_decision.triggered = false`）。
备用方案（`qwen3-rerank` 纯 HTTP，零下载）已确认可行，需要时再开。

### 一个真实的缺陷与修复（中文提问被爬虫文件污染）

`knowledge/` 里有两个爬虫产物（`cg_posts_index.md`、`overview_child_links.md`），
它们没有政策正文，却是**全库唯一含中文**的文本。中文提问时 **BM25 把它们顶到前二名**，
挤掉真实证据。修复方式：新增开关 `RAG_EXCLUDE_INDEX_DOCS`（默认 `1`），
把它们**剔出检索语料**（文件仍留在 `knowledge/` 里，不删）。

重建索引后：**15 → 13 文件、303 → 292 块、索引块 11 → 0**。
复测中文提问，真实证据回到引用里，回答正确给出「1,000 粉丝 / 18 岁」并标注 `[4][5]`。

### 多模态增益（6 条冻结集，replay）

在文本评测之外，另有一套**图片评测**：同一问题**纯文字 vs 并入图片洞察**，看证据召回的变化
（判定法同源，仍用 evidence 命中）。实测（hybrid）：

| 指标 | 值 |
|---|---|
| `recall@5`（纯文字问题） | 0.8333 |
| `recall@5`（并入图片洞察） | **1.0** |
| **`augmentation_uplift`** | **+0.1667**（命中 1 题 / 丢失 0 题） |
| 洞察结构化率 / 检索词命中率 / OCR 命中率 | 1.0 / 1.0 / 1.0 |

> ⚠️ 口径诚实：这是 **replay**（用评测集里的参考答案回放洞察），**只证明接线通**，
> 不等于识图质量。要评估真实识图须 `eval --multimodal --image-live`。
> 完整口径与增益来源见 [MULTIMODAL.md 第 6 节](MULTIMODAL.md)。

---

## 6. 为什么这么设计（要点）

- **为什么 RRF 而不是加权求和分数？** 向量给的是「距离」、BM25 给的是「词频分」，量纲不同、不可直接相加；
  RRF 只用**名次**，对量纲免疫。代价见第 5 节，如实记录。
- **为什么保留 `vector` 退路？** 实测证明 hybrid 在跨语言上不如纯向量；`--mode vector` 随时可切换。
- **为什么剔除索引文件？** 见第 5 节——不剔就会污染中文检索，这是**实测反推出来的设计**。
- **为什么可插拔 Embeddings？** 让「真实语义」与「离线测试」用同一套接口，单测才能 0 网络跑 156 项。
- **为什么「看图」也做成可插拔后端？** 与 Embeddings 同源思路：`vision.py` 提供真实 VLM（`DashScopeVision`）
  与离线假件（`FakeVision`）两种实现，多模态评测也能 0 网络 replay（`--multimodal` 默认即 replay）。
- **为什么用「哨兵回执」而不是让模型自由说「我不知道」？** 自由文本没法稳定分流：分不清
  「问题越界（Type-2）」还是「范围内但缺料（Type-3）」，而后端对这两者动作完全不同。
  用固定格式的哨兵把「答不上来」变成**可解析的信号**，据此分档兜底（见第 1 节表）。
- **为什么 Type-3 要落台账而不是丢弃？** 用户明说了「待丰富 Knowledge 后会主动联系答复」——
  那就必须**先记下来**。台账用 JSONL（一行一条、append-only、可 git diff、无额外依赖），
  同题在 `open` 时只累加 `asked_count`，避免重复刷屏；`asker` 字段为发布后回联预留。
- **为什么用 LangGraph「薄图」而不是继续堆过程式代码？** 链路分支（缺口才记账）若散落在调用方，
  「链路长什么样」就没有**单一事实来源**；用薄图把现有**纯函数**编成显式工作流，加节点不必改多处。
  详见 [DESIGN.md 第 6 节](DESIGN.md)。

完整取舍见 [DESIGN.md](DESIGN.md)。

---

## 7. HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 健康检查（含索引状态、语料大小、当前模型） |
| `POST` | `/retrieve` | 只召回：返回片段 + 名次 + 分数 + 命中通道（用来观察「检索本身」好不好） |
| `POST` | `/answer` | 召回 + 生成：返回答案 + 引用 + 用到的上下文（完整链路）；若为 Type-3 缺口，响应里多一个 `gap` 字段回报已入台账；缺口态还会跑可答性裁判复核，结论放在 `gap_verdict`（判「其实答得上」则不记账） |

`/answer` 的请求体**可选**附一张图：`image_base64`（裸 base64 或 `data:image/png;base64,...` 皆可）+ 可选 `image_mime`。
**有图**时才走 vision 节点，响应里多一个 `image_insight`（VLM 的洞察）；**不给图则与纯文本完全一致**。

```bash
# 纯文本
curl -s localhost:8000/answer -H 'content-type: application/json' \
  -d '{"question": "多少粉丝才能开直播？", "mode": "hybrid"}'

# 带图（可选）
curl -s localhost:8000/answer -H 'content-type: application/json' \
  -d '{"question": "这张图里的规则是什么？", "image_base64": "<base64>", "image_mime": "image/png"}'
```

> **前端交互原则**：**支持用户上传图片，但不强化引导**——图片识别是较难的模块，
> 优先引导用户**输入文字**（文字链路更稳、更便宜、更易评测），图片作为**可选的补充**。
> 因此 `image_base64` 保持**可选项**、不做引导性默认。详见 [MULTIMODAL.md 第 5 节](MULTIMODAL.md)。

> `/answer` 内部由一张显式编排图（`liverag/graph.py`）驱动：`（有图?）vision → retrieve → answer →（缺口?）judge → record_gap`，
> 见 [DESIGN.md 第 6 节](DESIGN.md)。可答性裁判**只在缺口态才跑**，避免与哨兵重复计费。

> 只有两个业务端点：教学型 demo 的重点是链路；`ingest` 与 `eval` 是一次性动作，留在 CLI 更合适——
> 塞进 HTTP 只会逼你想任务队列、进度回传这些与教学目标无关的东西。

---

## 8. 已知限制

- **跨语言是弱项**：hybrid 的跨语言 recall@5 只有 0.8571，且低于纯向量（0.9286）；q30、q32 两题未命中。
- **LLM 裁判有 run-to-run 抖动**：`temperature=0` 也不保证可复现，`faithfulness`/`citation` 是**信号**不是判决。
- **评测集规模小**（40 题）：够看趋势，要当硬门槛还需扩样。
- **BM25 中文分词是「单字 + 双字 bigram」**（为免引入 `jieba` 依赖）：够用，但不如真正的分词器。
- **`ask()` 是单轮**：多轮对话未实现，实现路径见 [RAG-FOR-PM.md](RAG-FOR-PM.md) 与 notebook 第 9 节。
- **Type-3 的「回联提问者」只做了预留**：台账里 `asker` 字段与 `--review` 的草稿答案已就位，
  但暂无「发布后记住提问者身份 → 主动通知」的通道（依赖真实上线后的用户体系）。
- **Type-3 分档靠模型输出哨兵**：模型可能把「范围内但缺料」误判成 `out_of_scope`，
  或反过来；解析时**缺失/无法识别的 SCOPE 一律按 `in_scope` 处理**（宁可多记缺口，不遗漏）。
- **多模态评测默认是 replay，不等于识图质量**：`eval --multimodal` 默认用评测集里的参考答案回放，
  只验证「洞察 → 增强检索 → 引用」接线通不通；要评估真实识图，必须加 `--image-live`（需要 Key、有网络成本）。
- **有图多一次 VLM 调用**：无图场景零额外成本；有图时生成模型仍为 DeepSeek（不读图），看图由 `qwen3-vl-plus` 单独完成。
- **图片证据与文本证据同权**：洞察被前置为 `[1]`，图与文字证据冲突时仍由生成模型按提示词裁决，暂无更强的冲突消解。
- **不做**：Docker、前端 UI、本地 rerank 模型、LangSmith、OCR 专用模型、图片内容安全过滤、多图输入（均超出本次教学目标）。

---

## 9. 相关文档

- [RAG-FOR-PM.md](RAG-FOR-PM.md) —— **面向零基础 PM 的 RAG 入门**：用本项目讲清「RAG 是什么、六个环节各自干嘛、怎么评测、中文问英文答的原理」。
- [DESIGN.md](DESIGN.md) —— **设计取舍**：为什么 RRF、为什么剔除索引文件、为什么可插拔 Embeddings、为什么 hybrid 保留 vector 退路、为什么用 LangGraph 薄图编排（第 6 节）。
- [EVALUATION.md](EVALUATION.md) —— **评测口径与完整结果**：40 条冻结集怎么来、E1/E2/E3 全表、分类/语言拆解、rerank 判据、诚实记录 RRF 的跨语言代价。
- [MULTIMODAL.md](MULTIMODAL.md) —— **图片理解（多模态）**：为什么把图「翻译成文本」、vision 条件节点如何零回归、洞察 JSON 契约、CLI/HTTP 用法、replay vs live 评测与召回增益、已知限制。
- [evals/question_bank.md](evals/question_bank.md) —— **三类问题题库**（各 5 题）：Type-1 带预期答案与 Knowledge 出处、Type-2 越界题的兜底话术、Type-3 缺口题与闭环流程。
- [RESTART-GUIDE.md](RESTART-GUIDE.md) —— **重启与排障**：环境/密钥就位、常用命令、notebook 内核坑、常见报错速查。
- `rag-lab.ipynb` —— 把上述一切**跑给你看**的演示 notebook（11 节 0–10，已执行）。

---

## 10. 许可

- 本项目**代码**以 [MIT License](LICENSE) 开源（© 2026 Philip Guan）。
- `knowledge/` 下的**语料**为 TikTok 官方公开的政策与 FAQ 文档，版权归原权利人所有；
  此处仅用于技术演示与离线评测，**不构成任何官方声明**，与 TikTok / ByteDance 无隶属关系。
