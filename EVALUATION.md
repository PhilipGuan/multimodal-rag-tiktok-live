# 评测报告：E1/E2/E3 三系统对比（`multimodal-rag-tiktok-live`）

> 本文件是 [README.md](README.md) 第 5 节的展开。所有数字来自 `evals/report.json` 与
> `evals/report_judge.json`，可用 `python -m liverag eval` 复现。

---

## 1. 评测口径：可复现、可自检

### 1.1 冻结评测集

`evals/golden_set.json` 共 **40 条**，一经冻结**不得修改**（任何改动都会让历史指标失去可比性）。

| 分类 | 条数 | 说明 |
|---|---|---|
| `faq_fact` | 13 | FAQ 里的确定性事实（粉丝数、时长、数量上限…），英文提问 |
| `policy_rule` | 13 | 政策条款（是否允许某类内容），英文提问 |
| `cross_lingual` | 14 | **中文提问**，答案在英文语料里 |

### 1.2 指标定义

| 指标 | 定义 |
|---|---|
| `recall@5` | 返回的前 5 条里包含任意一条「证据片段」即算命中 |
| `MRR@10` | 首个命中的名次取倒数（第 1 名 = 1.0，第 2 名 = 0.5…），未命中 = 0，再对全部题目取平均 |
| `MRR@5` | 同上，只在 top-5 内计算（用于分类/分语言拆解） |

### 1.3 证据判定与切块参数解耦（关键设计）

评测集里**每条问题都带一段从语料逐字复制的证据串**（如 `1,000 followers`、`We will notify`）。
判定方式：**召回的任意一块文档内容包含该证据串即命中**。

这样做的好处：**换切块大小、换分块策略，评测集都不用动**——评测衡量的是「有没有找到那段证据」，
而不是「有没有恰好切出同一块」。避免「为了让评测好看去调切块」这种自欺。

### 1.4 评测集自检：证据覆盖率

跑评测前，先验证**每条证据串都能在语料里原样找到**（否则说明评测集写错了）。

```
证据覆盖率（评测集自检）: 75/75 = 100.0%
```

> 期间确实抓到一个真 Bug：q31 的证据写的是 `we will notify you...`，语料原文是 `We will notify you...`（首字母大写）。
> 修正后覆盖率从 98.7% 回到 100%。**这个自检就是为了防这类静默错误。**

---

## 2. 完整结果

### 2.1 总表

| 系统 | recall@5 | MRR@10 | 英文 MRR@5 | 跨语言 recall@5 |
|---|---|---|---|---|
| `vector`（E1） | **0.975** | **0.8071** | 0.7962 | **0.9286** |
| `bm25`（E2） | 0.650 | 0.4927 | 0.7260 | 0.1429 |
| `hybrid`（E3） | 0.950 | 0.8063 | **0.8429** | 0.8571 |

### 2.2 按分类拆解（`by_category`）

| 分类 | n | vector recall@5 / MRR@5 | bm25 recall@5 / MRR@5 | hybrid recall@5 / MRR@5 |
|---|---|---|---|---|
| `faq_fact` | 13 | 1.0 / 0.7846 | 0.9231 / 0.7917 | 1.0 / 0.8269 |
| `policy_rule` | 13 | 1.0 / 0.8077 | 0.9231 / 0.6603 | 1.0 / 0.8590 |
| `cross_lingual` | 14 | 0.9286 / 0.8274 | 0.1429 / 0.0595 | 0.8571 / 0.7381 |

### 2.3 按语言拆解（`by_lang`）

| 语言 | n | vector recall@5 / MRR@5 | bm25 recall@5 / MRR@5 | hybrid recall@5 / MRR@5 |
|---|---|---|---|---|
| `en` | 26 | 1.0 / 0.7962 | 0.9231 / 0.7260 | 1.0 / **0.8429** |
| `zh` | 14 | **0.9286** / 0.8274 | 0.1429 / 0.0595 | 0.8571 / 0.7381 |

---

## 3. 诚实记录：RRF 在跨语言上的代价

**朴素预期**是「融合必然优于单条通道」。本项目的数据**推翻了这个预期**，如实记录：

- ✅ **英文上，融合真的有用**：MRR@5 从 0.7962（vector）→ **0.8429**（hybrid）。BM25 在英文关键词匹配上精确，
  帮向量把「确切字面」的片段往前提，收益真实。
- ❌ **跨语言上，融合反而有害**：recall@5 从 0.9286（vector）→ **0.8571**（hybrid），掉了 7 个百分点。

### 根因（已定位到具体题）

中文查询里夹带的 **ASCII 词**是罪魁：

| 题号 | 中文问题 | 夹带的 ASCII 词 |
|---|---|---|
| q30 | 已经用掉的 `Coins` 还能退款吗？ | `Coins` |
| q34 | 哪些内容不会被推荐进「`For You`」信息流？ | `For You` |

这些 ASCII 词会让 BM25 命中一批**「字面沾边、语义无关」的英文片段**。
而 RRF 的规则是「**只用名次、且奖励在两通道都出现的候选**」——
于是这些噪声片段的 RRF 分数被抬高，把向量**本已排第 1 的正确答案挤出 top-5**：

```
q30「已经用掉的 Coins 还能退款吗？」
   vector: 正确答案 #1
   hybrid: 正确答案 #6   ← 被 BM25 的 Coins 噪声挤出 top-5
```

### 这就是 RRF 的代价

> RRF（`score = Σ 1/(k + rank)`）**只看名次、不看分数强弱**。
> 所以一个「弱通道」的噪声名次，和一个「强通道」的有效名次，**权重完全相等**。
> 通道不可靠时（本例中 BM25 对中文提问基本失明），融合反而会拖后腿。

**结论**：RRF 不是免费的午餐。它适合「两个通道都还算靠谱」的场景；
当某个通道在特定子群体上系统性失效时，融合需要加**通道可信度加权**或**按查询语言切换模式**——
本项目把这一点**如实记录为已知限制**，不做过度工程。

---

## 4. Rerank（E4）判据：不触发

第二阶段的 rerank 是否实施，**由第一阶段指标自动决定**（判据写在代码里，不靠拍脑袋）：

```
criterion: recall@5 < 0.85 或 MRR@10 < 0.70   → 实施 E4
实测:      recall@5 = 0.95（≥0.85） / MRR@10 = 0.8063（≥0.70）
decision:  不实施 E4 —— 基已达线
```

`report.json` 中 `rerank_decision.triggered = false`。

> **备用方案已确认可行**：`qwen3-rerank` 是**纯 HTTP 调用**，无需下载模型权重（**零下载**）。
> 一旦指标跌破判据，可随时开启，不需要改动现有链路结构。

---

## 5. LLM 裁判：faithfulness / citation

`recall@k` 只衡量「检索有没有找到证据」，衡量不了「答案有没有胡说」。于是引入 **LLM 裁判**——
让另一个 LLM 拿着证据去审这份答案（`evals/report_judge.json`）。

| 指标 | 值 | 裁判条数 |
|---|---|---|
| `faithfulness`（答案是否被证据支持） | 0.9 | 40 |
| `citation_ok`（引用编号是否正确） | 0.925 | 40 |

### 反向验证：裁判真能抓幻觉

为确认裁判不是「橡皮图章」，做了一次刻意喂假答案的测试：

- 正常答案 → 裁判给 `faithful=True` / `all_supported=True`；
- 故意编造「`500 followers / 21 years old [9]`」→ 裁判给 `faithful=False`，并指出 `invalid_citations=[9]`。

**裁判确实能识别幻觉。** 但注意其概率性：

> LLM 裁判本身也有 **run-to-run 抖动**，`temperature=0` 也不保证可复现。
> 所以 `faithfulness` / `citation` 是**审查信号**，不是最终判决。

### 两个踩过的坑（详见 [DESIGN.md](DESIGN.md)）

1. **提示词必须含 "json" 字样**：DeepSeek 的 `json_mode` 会校验提示词里是否出现 `json`，
   否则报 `400 Prompt must contain the word 'json'`。三个裁判提示词都已显式加入 JSON 输出指令。
2. **`with_retry()` 后不能再 `with_structured_output()`**：必须先拿结构化能力，再套重试。

---

## 6. 题库：三类问题各 5 题（`evals/question_bank.*`）

`golden_set.json` 测的是「**能不能找到证据**」（每题都有正解），
但它**测不到**两种更接近真实用户的情形：问了库外的、问了库里还没有的。
为此另建一份**题库** `evals/question_bank.md` + `question_bank.json`（3 类 × 5 题）：

| 类型 | 期望 `status` | 期望表现 | 交付内容 |
|---|---|---|---|
| **Type-1 可答** | `answered` | 用中文作答并标注 `[n]` 引用 | 每题给出**预期答案** + **Knowledge 出处**（标题 › 小节 + 源链接 + 本地文件行号 + 原文片段） |
| **Type-2 越界** | `out_of_scope` | 婉拒并提示换 TikTok LIVE 相关问题 | 每题说明**为何越界** + 统一的兜底话术 |
| **Type-3 缺口** | `in_scope_gap` | 如实说「暂时无法回答，丰富后会主动联系」 | 每题说明**为何属范围 / 缺什么 / 已知相关原文**，并落台账 |

**三类问题的判定入口**：

```bash
# Type-1：正常答案 + 引用
python -m liverag ask "多少粉丝才能开直播？开播的年龄限制是多少？" --mode hybrid

# Type-2：越界 —— 看 out_of_scope 兜底话术
python -m liverag ask "帮我用 Python 写一个快速排序"

# Type-3：范围内但缺料 —— --capture 把问题写进缺口台账
python -m liverag ask "Diamonds 提现的兑换比例是多少？" --capture
python -m liverag gaps          # 看维护者待办
python -m liverag gaps --review # 补料后用裁判复核能否作答
```

### 可答性裁判（answerability）

第 5 节的裁判判「答案对不对」，但 Type-3 复核要判的是**另一个问题**：
**「仅凭现有资料，能不能完整回答这个问题」**——它在**生成答案之前**跑，**不吃答案**：

```python
fn(question, hits) -> AnswerabilityVerdict(answerable, missing, reasoning)
```

| 输出字段 | 含义 |
|---|---|
| `answerable` | 仅凭这些资料能否完整、准确回答 |
| `missing` | 若不能，列出缺失的关键信息点（可空） |
| `reasoning` | 一句话理由 |

- 可答 → 缺口记录标记 `resolved` 并生成**草稿答案**（供人工确认后回联）；
- 不可答 → 缺口保持 `open`，`missing` 告诉维护者**还缺什么**。

> 与 faithfulness/citation 一样，这也是 LLM 裁判，同样有 run-to-run 抖动——
> 复核结论是「**可进入人工回联**」的信号，不是自动发出的答复。

---

## 7. 怎么复现

```bash
# 三系统指标（写入 evals/report.json）
python -m liverag eval

# hybrid + LLM 裁判 40 条（写入 evals/report_judge.json）
python -m liverag eval --modes hybrid --judge --judge-limit 40 --out evals/report_judge.json

# 只跑前 10 条快速冒烟（默认不写文件，不会覆盖上面那份正式报告）
python -m liverag eval --limit 10
```

> 冒烟跑（带 `--limit` 且未显式给 `--out`）**默认不落盘**，就是为了避免「随手冒个烟」把交付用的
> `evals/report.json` 覆盖成残缺版本。要落盘就显式 `--out`。

> 评测矩阵：E1 = 纯向量（top5）；E2 = 纯 BM25（top5）；E3 = 向量 top20 + BM25 top20 → RRF(k=60) → top5。
> E4（条件 rerank）按判据未触发。

---

## 8. 已知局限

- **样本小**（40 题）：够看趋势、够防回归；要当硬门槛需扩样（往 `golden_set.json` 加题即可，规则见文件内 `meta`）。
- **问卷集 ≠ 冻结评测集**：`question_bank.*` 是**演示+诊断**用的题库，不参与硬指标计算；
  硬指标只认 `golden_set.json`。
- **分类/语言子集更小**（如跨语言仅 14 题）：单题翻转会让比例大幅摆动，解读需谨慎。
- **LLM 裁判抖动**：多次跑同一份数据，`faithfulness` 会有小幅波动；`answerability` 亦然。
- **跨语言是短板**：hybrid 跨语言 recall@5 = 0.8571，低于纯向量；根因见第 3 节。
- **Type-3 的回联未打通**：草稿答案与 `asker` 字段已预留，主动通知依赖上线后的用户体系。
