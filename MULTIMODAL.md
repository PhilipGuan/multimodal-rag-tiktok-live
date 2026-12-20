# 图片理解（多模态）· 设计、用法与评测

本项目在**纯文本 RAG** 之上，叠加了一条**可选的图片理解链路**：用户随问题附一张图，
先由 VLM（`qwen3-vl-plus`）把图「翻译」成一段**结构化洞察文本**，再并入下游的检索与生成。
**不给图时，这条链路根本不执行，纯文本行为一字不改。**

一句话定位：**让「看图」成为一个可插拔的前置节点，而不是把整条链路换成多模态模型。**

---

## 1. 第一性原理：为什么图片要「翻译成文本」再往下走

本项目的回答模型由 `LLM_PROVIDER` 决定，默认是 **DeepSeek（不支持读图）**。
「看图」必须交给一个**有视觉能力的模型**（Vision-Language Model, VLM）。两条路：

| 方案 | 做法 | 代价 |
|---|---|---|
| (a) 整条链路换成 VLM | 生成模型直接换成多模态模型 | 破坏「纯文本零回归」；文本问答也被绑到一个更贵、更慢的模型上 |
| (b) **独立 vision 前置节点** | VLM 只负责出洞察文本，下游一切照旧 | 需要维护一个额外后端；多一次 VLM 调用（**仅在有图时**） |

**本项目选 (b)：图片能力与回答模型解耦。** 好处是三重的：

1. **零回归**：无图路径的提示词、检索、评测**完全不变**（`tests/test_vision.py` 里有一条专门的回归断言）。
2. **可评测**：洞察是一段**有契约的 JSON**（见第 3 节），能被离线 replay、能被断言。
3. **可插拔**：VLM 换成 `qwen3-vl-plus` / 其它视觉模型，只是换一个后端类（`liverag/vision.py`）。

这与 `embeddings.py` 的思路一脉相承：**真实后端 + 离线假件，共用一套接口。**

---

## 2. 架构：一个「仅有图才走」的条件节点

编排图（`liverag/graph.py`）在原有链路前面加了一个 `vision` 节点，并用**条件边**决定入口：

```
START ─┬─(带图片?)─► vision ─┐          vision：VLM 出结构化洞察
       │                    │                  {summary, ocr_text, domain_hint, search_terms}
       └─(无图)─────────────┴─► retrieve ─► answer ─(status==in_scope_gap?)─► judge ─► record_gap ─► END
                                              └─(其他状态)──────────────────────────────────────► END
```

- `route_entry = "vision" if state.get("image") else "retrieve"` —— **有图才进 vision，无图直接进 retrieve**。
- `vision → retrieve` 之间：把洞察的 `search_terms`**并入检索查询**（增强召回），
  并把洞察本身**变成一条可引用的证据片段**（`metadata["doc_kind"] == "image"`，前置为 `[1]`）。
- `answer` 节点据此在系统提示词里**追加**一句「附带的图片同样是可用依据」——
  **纯文本路径不含该标记，提示词一字不改**（`liverag/generate.py` 的 `IMAGE_NOTE`）。

> 设计要点：洞察被包装成一条 `Hit`（复用 `liverag/retrieve.py` 的数据结构），
> 于是**下游零改动**就能像引用普通片段那样引用图片（`[1]`）。

---

## 3. 洞察的文本契约

VLM 被要求**只输出一个 JSON 对象**（便于解析、便于断言、便于 replay）：

```json
{
  "summary":     "一句话描述图片内容（语言跟随用户问题）",
  "ocr_text":    "逐字抄录图中可读到的关键文字；没有则空串",
  "domain_hint": "这张图大致属于什么领域",
  "search_terms": ["用于检索知识库的关键词", "中英文皆可，2-6 个"]
}
```

- 解析失败**绝不**让链路 500：`parse_insight()` 会**降级**为「把模型原文当成 summary」（`liverag/vision.py`）。
- `search_terms` 是**增强检索的抓手**：图片里写的专有名词（`1,000 followers`、`30 days`）能补上
  文字问题里没有的关键词，把证据拉回 top-k。
- `ocr_text` 让「图里写了什么」可被**逐字核对**，而不是让模型自由转述（减少幻觉）。

---

## 4. 配置

沿用 `RAG_*` / `QWEN_*` 前缀隔离范式，**新增能力只新增前缀，绝不复用同名变量**：

```dotenv
# 视觉（vision）：backend 可选 dashscope(qwen3-vl-plus) | fake（离线测试）
RAG_VISION_BACKEND=dashscope
QWEN_VL_MODEL=qwen3-vl-plus
```

| 变量 | 归属 | 谁读 |
|---|---|---|
| `RAG_VISION_BACKEND` | 视觉后端选择 | `vision.py` / `config.py` |
| `QWEN_VL_MODEL` | 视觉模型名（与对话 `QWEN_MODEL`、向量 `QWEN_EMBEDDING_MODEL` **分开命名**） | `vision.py` |
| `QWEN_API_KEY` / `QWEN_BASE_URL` | DashScope 凭据 | **三处共用**（向量 / 对话 / 视觉，同一站点同一把 Key） |

运行任意子命令都会打印配置自检，其中一行即「视觉后端 : dashscope model=qwen3-vl-plus」。

---

## 5. 用法

### CLI

```bash
# 有图：先看图 → 增强检索 → 作答（中文问、英文证据、中文答均可）
python -m liverag ask "这张图里的开播门槛是什么？" --image evals/images/tiktok_live_go_live_requirements.png

# 无图：与纯文本版完全一致
python -m liverag ask "多少粉丝才能开直播？"
```

### HTTP（`POST /answer`）

图片是**可选**字段（`image_base64`），兼容裸 base64 与 `data:image/png;base64,...` 两种形态：

```bash
curl -s localhost:8000/answer -H 'content-type: application/json' \
  -d '{"question": "这张图里的规则是什么？", "image_base64": "<base64>", "image_mime": "image/png"}'
```

有图时响应里多一个 `image_insight` 字段（VLM 的洞察），便于前端展示「它看懂了什么」。

### 前端交互原则（重要）

> **支持用户上传图片，但不强化引导。** 图片识别是较难的模块，
> **优先引导用户输入文字**——文字链路更稳、更便宜、更易评测；图片作为**可选的补充**存在。

所以：`/answer` 端点的 `image_base64` 是**可选项**，不做引导性默认；
界面文案应把「打字提问」放在主位，上传入口保持克制。

---

## 6. 评测：图片洞察 → 检索增强 → 证据命中

冻结评测集：[evals/golden_set_multimodal.json](evals/golden_set_multimodal.json)（6 条，含 6 张样例图）。
判定法与文本评测同源（evidence 命中），但**多问两件事**：

1. **图片洞察有没有结构化**（VLM 出没出 `summary / ocr_text / search_terms`）；
2. **把洞察并入检索，相比「只用文字问题」有没有召回增益**（`augmentation_uplift`）。

```
python -m liverag eval --multimodal              # 离线 replay（只验证接线，0 网络、0 额度）
python -m liverag eval --multimodal --image-live # 真实 VLM 读图（需要 Key；才评估识图质量）
```

### replay 与 live：为什么要分两种

| 模式 | 洞察从哪来 | 验证什么 | 是否需要 Key |
|---|---|---|---|
| `replay`（默认） | 评测集里的 `replay_insight`（**参考答案**） | **接线通不通**：洞察 → 增强检索 → 证据前置 → 引用 | 否（0 网络） |
| `live` | 真实 VLM 现读图 | **识图质量**：OCR 准不准、检索词给得对不对 | 是 |

> 这与 `FakeEmbeddings` 同一取向：**单测/replay 只回答「逻辑对不对」，
> 「语义/识图准不准」交给 live 评测**。用 replay 量出的分数**不能**当作识图能力的证据。

### 实测（replay，hybrid，6 条冻结集）

| 指标 | 值 |
|---|---|
| `recall@5`（纯文字问题） | 0.8333 |
| `recall@5`（并入图片洞察） | **1.0** |
| **`augmentation_uplift`** | **+0.1667**（命中 1 题 / 丢失 0 题） |
| 洞察结构化率 / 检索词命中率 / OCR 命中率 | 1.0 / 1.0 / 1.0 |

**增益来源**：m01 的中文问题「这张截图里的开播门槛是什么？」在纯文字下**没能**召回证据；
VLM 的 `search_terms`（`followers` / `LIVE` / `1000 followers`）并入查询后，证据被拉回 top-5。
**这正是「看图」的价值所在**——补上文字里没有、但图里有的关键词。

完整报告：[evals/report_multimodal.json](evals/report_multimodal.json)。

---

## 7. 已知限制（如实记录）

- **replay 不等于识图质量**：默认评测用参考答案回放，只证明「接线通」；
  要评估真实识图，必须 `--image-live`（需要 Key、有额度与网络成本）。
- **VLM 可能跑偏**：`parse_insight` 对解析失败做降级（整段当 summary），
  但**降级本身是信号**——结构化率为 1 才说明 VLM 稳定遵守了契约。
- **多一次调用成本**：有图场景比纯文本多一次 VLM 调用（无图场景零额外成本）。
- **图片证据与文本证据同权**：洞察被前置为 `[1]`，若图与文字证据冲突，仍由生成模型按提示词裁决，暂无更强的冲突消解。
- **不做**：OCR 专用模型、图片内容安全过滤、多图输入（均超出本次教学目标）。

---

## 8. 与 `05-multimodal-rag-chatbot`（F5）的关系

本能力是把 F5 的多模态 demo **收敛进一个有代表性的旗舰项目**：
F5 证明了「图片 → VLM → 问答」可行；本项目把这条能力**编进显式工作流图**（第 2 节），
并为它补上**冻结评测集与增益指标**（第 6 节）——从「能跑的 demo」变成「可评测、可解释、可离线测」的一环。
