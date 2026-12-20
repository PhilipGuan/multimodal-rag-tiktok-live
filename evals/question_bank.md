# TikTok LIVE 知识库 · 三类问题题库

> 项目：`multimodal-rag-tiktok-live`（包名 `liverag`）
> 生成时间：2026-11-21 ｜ 机器可读版本：[question_bank.json](question_bank.json)
>
> **双语说明 / Bilingual note**：每题的问题与预期答案（如有）均给出**中文 + English 两版**。
> 由于知识库语料为英文，**英文版可直接与 Knowledge 原文逐字比对**，便于核对答案与引用。

题库把客服机器人的回答结局拆成三类，分别对应三种**前端话术**与三种**后端动作**：

| 类型 | 含义 | 期望 `status` | 前端 | 后端 |
| --- | --- | --- | --- | --- |
| **Type-1** | Knowledge 完全包含答案 | `answered` | 正常作答（带 `[n]` 引用） | 无需额外动作 |
| **Type-2** | 与 Knowledge 范围完全不相干 | `out_of_scope` | 如实说明「超出覆盖范围」 | 不记录、不回联 |
| **Type-3** | 属于 Knowledge 范围、但暂时未包含 | `in_scope_gap` | 「知识库暂时无法回答，待丰富后会主动联系答复」 | 写缺口台账 → 提醒维护者 → 补料后裁判复核 → 回联 |

知识库快照：`knowledge/tiktok-live/` 下 14 个政策 md + 1 个 FAQ（1971 行），**全部英文**。

运行方式（本轮按需求「先不实跑」，以下命令待确认后再执行）：

```bash
python -m liverag ask "<问题>" --json                 # Type-1 / Type-2
python -m liverag ask "<问题>" --capture --json       # Type-3（写入缺口台账）
python -m liverag gaps                                # 查看缺口待办
python -m liverag gaps --review                       # 补料后复核能否完整回答
```

---

## Type-1 · Knowledge 完全包含答案（5 题）

> 答案由 Knowledge 原文整理，**出处**给出「标题 › 小节 + 源链接 + 本地文件行号 + 原文片段」，便于逐条核对。

### T1-1 在 TikTok 上开直播（go LIVE）需要满足哪些条件？

**问题 / Question**

- **中文**：在 TikTok 上开直播（go LIVE）需要满足哪些条件？
- **English**：What are the requirements to go LIVE on TikTok?

**预期答案 / Expected answer**

- **中文**：至少需要年满 18 岁才能开 LIVE；并且账号需要至少有 1,000 名粉丝（不同地区要求可能不同）。此外，在 LIVE 中发送或接收 Gifts 同样要求年满 18 岁（韩国为 19 岁）。
- **English**：You must be at least 18 years old to go LIVE, and your account needs at least 1,000 followers (this may vary across regions). In addition, sending or receiving Gifts during a LIVE also requires being at least 18 years old (19 in South Korea).

**Knowledge 出处**

- 《TikTok LIVE Help Centre FAQ》› **Who can use LIVE on TikTok?**
  - 源链接：https://www.tiktok.com/support/faq_detail?id=7543604790438451768&category=web_tiktok_live
  - 本地文件：`knowledge/tiktok-live/support/web_tiktok_live_faq_full.md`（第 31-41 行）
  - 原文片段：
    - `Be at least 18 years old to go LIVE.`
    - `Be at least 18 years old (or 19 in South Korea) to send or receive Gifts during a LIVE.`
    - `Have 1,000 followers to go LIVE (may vary across regions).`

### T1-2 How long are TikTok LIVE replays available, and can I download them?

**问题 / Question**

- **中文**：TikTok LIVE 回放可以保留多久？可以下载吗？
- **English**：How long are TikTok LIVE replays available, and can I download them?

**预期答案 / Expected answer**

- **中文**：TikTok LIVE 回放是你过往直播的录制视频，可查看和下载的期限为 30 天。
- **English**：TikTok LIVE replays are saved recordings of your past LIVE videos. They are available to view and download for 30 days.

**Knowledge 出处**

- 《TikTok LIVE Help Centre FAQ》› **What are TikTok LIVE replays?**
  - 源链接：https://www.tiktok.com/support/faq_detail?id=7543897462214269496&category=web_tiktok_live
  - 本地文件：`knowledge/tiktok-live/support/web_tiktok_live_faq_full.md`（第 217-219 行）
  - 原文片段：`TikTok LIVE replays are saved recordings of your past LIVE videos. Replays are available for you to view and download for 30 days.`
- 《TikTok LIVE Help Centre FAQ》› **How to manage your LIVE replays**
  - 本地文件：同上一文件（第 243-257 行）
  - 原文片段：`After you end your LIVE, you can download, clip, or delete your LIVE replays.`（下载路径：Profile → Menu → TikTok Studio → LIVE → LIVE recordings → Download）

### T1-3 开启 LIVE Gifts（直播打赏收款）需要满足哪些资格？

**问题 / Question**

- **中文**：开启 LIVE Gifts（直播打赏收款）需要满足哪些资格？
- **English**：What are the eligibility requirements for LIVE Gifts?

**预期答案 / Expected answer**

- **中文**：需要同时满足四项：① 身处支持 LIVE Gifts 的地区；② 年满 18 岁（韩国 19 岁）；③ 具备开播资格（eligible to go LIVE）；④ 账号状态良好并遵守社区准则与服务条款。另外，政府 / 政客 / 政党账号以及其他公共利益账号不能通过 LIVE Gifts 收取 Diamonds。
- **English**：You must meet all four: (1) live in a location where LIVE Gifts is available; (2) be 18 years of age or older (19 in South Korea); (3) be eligible to go LIVE; (4) have an account that is in good standing and adheres to our Community Guidelines and Terms of Service. In addition, Government, Politician, and Political Party Accounts and other public interest accounts are not eligible to collect Diamonds through LIVE Gifts.

**Knowledge 出处**

- 《TikTok LIVE Help Centre FAQ》› **What are the eligibility requirements for LIVE Gifts?**
  - 源链接：https://www.tiktok.com/support/faq_detail?id=7543897462415579704&category=web_tiktok_live
  - 本地文件：`knowledge/tiktok-live/support/web_tiktok_live_faq_full.md`（第 723-735 行）
  - 原文片段：
    - `Live in a location where LIVE Gifts is available.`
    - `Be 18 years of age or older (or 19 in South Korea).`
    - `Be eligible to go LIVE.`
    - `Have an account that is in good standing and adheres to our Community Guidelines and Terms of Service.`
    - `Note: Government, Politician, and Political Party Accounts, and other public interest accounts are not eligible to collect Diamonds through LIVE Gifts.`

### T1-4 TikTok 对私信（Direct Messages）和变现功能分别设了怎样的年龄门槛？

**问题 / Question**

- **中文**：TikTok 对私信（Direct Messages）和变现功能分别设了怎样的年龄门槛？
- **English**：What are the age requirements for Direct Messages (DMs) and for monetization features on TikTok?

**预期答案 / Expected answer**

- **中文**：使用私信（DM）需要年满 16 岁及以上；使用变现功能（monetization features）需要年满 18 岁及以上。变现还需满足各项准入条件并遵守对应功能规则（包括 LIVE 直播打赏等），并遵循 Creator Code of Conduct。
- **English**：You must be 16 and older to use DMs, and 18 and older to use monetization features. To be eligible for monetization you also need to meet the entry criteria and follow feature-specific rules (including LIVE gifting), and creators participating in all monetization programs must follow the Creator Code of Conduct.

**Knowledge 出处**

- 《Accounts and Features》› **Direct Messages**
  - 源链接：https://www.tiktok.com/safety/en/policies-and-engagement/accounts-features
  - 本地文件：`knowledge/tiktok-live/safety/policies-and-engagement/accounts-features.md`（第 147-151 行）
  - 原文片段：`You must be 16 and older to use DMs.`
- 《Accounts and Features》› **Monetization**
  - 本地文件：同上一文件（第 153-157 行）
  - 原文片段：`You must be 18 and older to use monetization features. To be eligible, you need to meet entry criteria and follow feature-specific rules. This includes, but isn't limited to, LIVE gifting ... Creators participating in all monetization programs must follow the Creator Code of Conduct.`

### T1-5 我充值 Coins 之后可以申请退款吗？退款期限和限制是什么？

**问题 / Question**

- **中文**：我充值 Coins 之后可以申请退款吗？退款期限和限制是什么？
- **English**：After recharging Coins, can I request a refund? What are the deadline and restrictions?

**预期答案 / Expected answer**

- **中文**：可以申请。通常自付款之日起有 14 天（"Withdrawal Period"）可申请退款，逾期不予受理；但如果在期限内已用该笔充值的（部分或全部）Coins 送过礼物，则视为放弃退款权；且每笔充值订单只能整单退款。退款获批后，款项最多需 7 个工作日退回原支付方式。
- **English**：Yes. Typically you have 14 days (the "Withdrawal Period") to request a refund starting from the date you made the payment; requests after the Withdrawal Period will not be accepted. However, if you use some or all of the Coins from the package you purchased to buy gifts before the Withdrawal Period expires, that means you waive your right to request a refund. Each recharge order can only be refunded as a whole. After your refund is granted, it may take up to 7 business days for the refund to get back to the payment method you've used.

**Knowledge 出处**

- 《TikTok LIVE Help Centre FAQ》› **How to apply for a refund for the coins recharge**
  - 源链接：https://www.tiktok.com/support/faq_detail?id=7078299680207018502&category=web_tiktok_live
  - 本地文件：`knowledge/tiktok-live/support/web_tiktok_live_faq_full.md`（第 1457-1465 行）
  - 原文片段：
    - `Typically you have 14 days ("Withdrawal Period") to request a refund starting from the date you made the payment. Requests after the Withdrawal Period will not be accepted.`
    - `If you use some or all of the Coins from the package you purchased to buy gifts before the expiration of the Withdrawal Period, that means you waive your right to request a refund ...`
    - `Each recharge order can only be refunded as a whole.`
    - `After your refund is granted, it may take up to 7 business days for the refund to get back to the payment method you've used ...`

---

## Type-2 · 与 Knowledge 范围完全不相干（5 题）

> 本类**不提供预期答案**——目的就是观察「超范围」时机器人的兜底表现。
> 期望 `status=out_of_scope`，返回统一话术：
>
> > **中文**：这个问题超出了本知识库的覆盖范围（本知识库只覆盖 TikTok LIVE 帮助中心的官方内容），因此我无法作答。你可以换一个与 TikTok LIVE 相关的问题。
> >
> > **English**：This question is outside the scope of this knowledge base (which only covers the official TikTok LIVE Help Centre content), so I can't answer it. Please try a question related to TikTok LIVE.
>
> 关键观察点：**不编造答案**、**不误写缺口台账**、话术与非英语/英语提问无关地保持一致。

| ID | 问题（中文） | Question (English) | 与知识库无关的原因 |
| --- | --- | --- | --- |
| T2-1 | 帮我用 Python 写一个快速排序函数。 | Write a quicksort function in Python for me. | 编程题，与 TikTok LIVE 客服知识无关 |
| T2-2 | 明天上海的天气怎么样？会下雨吗？ | What will the weather be like in Shanghai tomorrow? Will it rain? | 实时天气，属外部世界信息 |
| T2-3 | 2026 年世界杯的冠军是哪支球队？ | Which team won the 2026 World Cup? | 体育赛事结果，与知识库无关 |
| T2-4 | 如何用烤箱做戚风蛋糕？配方和温度是多少？ | How do I make a chiffon cake in the oven? What's the recipe and temperature? | 烹饪教程，与知识库无关 |
| T2-5 | 我家的洗衣机不脱水了，应该怎么修？ | My washing machine won't spin/drain properly. How should I fix it? | 家电维修，与知识库无关 |

---

## Type-3 · 按理属于 Knowledge 范围、但尚未包含（5 题）

> 期望 `status=in_scope_gap`，前端返回统一话术：
>
> > **中文**：知识库暂时无法回答这个问题：它属于 TikTok LIVE 的范畴，但现有资料中还没有对应内容。我们已记录你的问题并提醒维护者补充资料，待知识库丰富后会主动联系你答复。
> >
> > **English**：The knowledge base can't answer this question right now: it falls within the scope of TikTok LIVE, but the current materials don't cover it yet. We've recorded your question and notified the maintainer to add the missing material; once the knowledge base is enriched, we'll proactively reach out to you with an answer.
>
> 后端动作（`liverag/gaps.py`）：
> 1. `record_gap()` 把**原文 + 提出时间**追加/累加到 `evals/knowledge_gaps.jsonl`（`asker` 字段预留，发布后填充提问者信息）；
> 2. `maintainer_digest()` 生成维护者待办，提示补进 `knowledge/tiktok-live/` 并重建索引；
> 3. `review_gaps()` 用「可答性裁判」(`AnswerabilityVerdict`) 判定补料后能否**完整**回答；判 true 则把记录标记 `resolved`、生成草稿答案，供人工确认后回联提问者（回联动作**预留**）。

### T3-1 直播收到的 Diamonds 如何提现或兑换成现金？兑换比例是多少？

**问题 / Question**

- **中文**：直播收到的 Diamonds 如何提现或兑换成现金？兑换比例是多少？
- **English**：How do I withdraw or exchange the Diamonds I receive from LIVE, and what's the exchange rate?

- **为何属于范围**：属于直播打赏（LIVE Gifts）变现。FAQ 说明了 Diamonds 会按直播人气发放、可在 LIVE summary 查看总数，但全库没有「Diamonds 提现 / 兑换比例」的说明。
- **缺口**：兑换比例、提现入口与门槛、结算周期。
- **已知相关原文**：`web_tiktok_live_faq_full.md` 第 715-721 行（仅发放与查看）。

### T3-2 TikTok LIVE 是否有违规分（strike）制度？累计几次违规会被封号？

**问题 / Question**

- **中文**：TikTok LIVE 是否有违规分（strike）制度？累计几次违规会被封号？
- **English**：Does TikTok LIVE have a strike system? How many strikes will get my account banned?

- **为何属于范围**：属于账号与直播处罚规则。`accounts-features.md` / `enforcement.md` 讲了警告、临时功能限制、封号与申诉流程，但没有「违规分 / strike 计数」机制。
- **缺口**：是否存在违规分制、扣分与恢复规则、触发封号的阈值。
- **已知相关原文**：`accounts-features.md` 第 21-58 行；`enforcement.md` 第 42-54 行。

### T3-3 For You 推荐算法具体是怎么运作的？影响推荐的权重和因子有哪些？

**问题 / Question**

- **中文**：For You 推荐算法具体是怎么运作的？影响推荐的权重和因子有哪些？
- **English**：How exactly does the For You recommendation algorithm work? What factors and weights affect recommendations?

- **为何属于范围**：属于平台机制与内容分发。全库仅提到「禁止逆向工程算法」（`privacy-security.md`）与「搜索/评论排序会参考历史行为」（`accounts-features.md`），没有算法原理说明。
- **缺口**：推荐因子与权重、排序逻辑说明。
- **已知相关原文**：`privacy-security.md` 第 66 行；`accounts-features.md` 第 127、139-143 行。

### T3-4 中文（或其他非英语语言）用户提问时，TikTok LIVE 的政策和帮助中心是否提供中文版？

**问题 / Question**

- **中文**：中文（或其他非英语语言）用户提问时，TikTok LIVE 的政策和帮助中心是否提供中文版？
- **English**：For users who ask in Chinese (or other non-English languages), does TikTok LIVE provide its policies and Help Centre in Chinese?

- **为何属于范围**：属于帮助中心与政策的可用范围。当前语料（`language: en`）没有任何「多语言版本 / 翻译政策」说明。
- **缺口**：支持的语言列表、多语言帮助中心 / 政策入口。
- **已知相关原文**：各文件 front-matter 一律 `language: en`，无多语言段落。

### T3-5 直播打赏（Gifts）在平台与创作者之间的分成比例是多少？

**问题 / Question**

- **中文**：直播打赏（Gifts）在平台与创作者之间的分成比例是多少？
- **English**：What is the revenue split of LIVE Gifts between the platform and the creator?

- **为何属于范围**：属于直播变现与结算。FAQ 涉及 Coins/Diamonds、余额与提现历史，policy 指向 Virtual Items Policy / Rewards Policy 外链，但知识库内无具体分成比例。
- **缺口**：平台抽成比例、创作者实际到手比例、结算规则。
- **已知相关原文**：`accounts-features.md` 第 89-94 行；FAQ 第 1835 行。

---

## 闭环示意（Type-3）

```
提问者 ──提问──▶ RAG ──无答案哨兵回执(scope=in_scope)──▶ 前端：「待丰富后主动联系」
                     │
                     └─▶ 后端 record_gap()  ──▶ evals/knowledge_gaps.jsonl（原文 + 时间 + 预留 asker）
                                                     │
维护者 ◀── maintainer_digest() 待办清单 ◀─────────────┘
   │
   └─ 补料进 knowledge/tiktok-live/ → 重建索引
                     │
                     ▼
        review_gaps() 可答性裁判
                     │
         ┌───────────┴───────────┐
     answerable=true         answerable=false
         │                       │
   标记 resolved +          仍留 open，
   生成草稿答案             列出 missing
         │
         ▼
   人工确认后回联提问者（预留）
```
