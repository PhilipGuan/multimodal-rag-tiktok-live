"""LLM 裁判：忠实度（faithfulness）、引用正确性（citation）、可答性（answerability）。

为什么要「裁判」而不是「字符串比对」？
-------------------------------------------------
RAG 的答案几乎没有标准答案——同一件事可以用十种说法表达，「和参考答案比对字符串」毫无意义。
所以业界做法是：**让另一个 LLM 拿着证据去审这份答案**，回答两个可判定的问题：
  ① faithfulness：答案里的每一句事实，是否都能在给出的参考资料里找到依据？（有没有编造）
  ② citation：答案标的 [n]，是否真的指向了支持它的那条资料？（有没有乱标引用）

第三个裁判（answerability）服务于「知识库缺口闭环」（见 `liverag/gaps.py`）：
  ③ answerability：**不给答案**，只给「问题 + 当前参考资料」，判断"仅凭这些资料能否完整回答"。
     维护者补充语料后重跑它——判 true，才说明这条缺口真的被填上了，可以回联提问者。

这是一种**结构化输出**应用：我们不想要一段散文，而是一个能进指标的布尔值 + 问题清单。
所以用 LangChain 的 `with_structured_output(Pydantic)`，让模型直接产出符合 schema 的对象。

踩坑记录（沿用 07 项目的教训）
-------------------------------------------------
`with_retry()` 之后的东西不再是「模型」，而是「链路上的 Runnable」，
它**没有** `with_structured_output()` 这种模型专属能力。
正确顺序是：**先用原生模型拿到结构化能力，再套重试**。
"""

from __future__ import annotations

import os

from pydantic import BaseModel, Field


class FaithfulnessVerdict(BaseModel):
    """裁判对「答案是否被证据支持」的判定。"""

    faithful: bool = Field(description="答案中所有事实性陈述是否都能由参考资料支持")
    unsupported_claims: list[str] = Field(
        default_factory=list, description="无法被参考资料支持的陈述；没有则留空数组"
    )
    reasoning: str = Field(default="", description="一句话理由")


class CitationVerdict(BaseModel):
    """裁判对「引用编号是否正确」的判定。"""

    checked_citations: list[int] = Field(default_factory=list, description="被检查的引用编号")
    invalid_citations: list[int] = Field(
        default_factory=list, description="指向不存在资料、或资料并不支持的引用编号"
    )
    all_supported: bool = Field(description="全部引用是否都有效且被支持")
    problems: list[str] = Field(default_factory=list, description="具体问题描述，没有则留空数组")
    reasoning: str = Field(default="", description="一句话理由")


class AnswerabilityVerdict(BaseModel):
    """裁判对「仅凭当前参考资料能否完整回答该问题」的判定（服务于缺口闭环）。"""

    answerable: bool = Field(description="仅凭参考资料能否完整、准确地回答该问题")
    missing: list[str] = Field(
        default_factory=list, description="若无法完整回答，缺失的关键信息点；没有则留空数组"
    )
    reasoning: str = Field(default="", description="一句话理由")


FAITHFULNESS_PROMPT = """你是 RAG 答案的严格审核员。请判断下面这份答案是否**完全**被参考资料支持。

判定规则：
- 只允许依据参考资料判断，不要用你自己的知识去「补」答案的正确性。
- 答案里任何陈述（数字、年龄、期限、规则）只要在参考资料中找不到依据，就记为一条
  unsupported_claims，并原文摘录该句。
- 答案说明「知识库中未找到相关依据」时，视为忠实（faithful=true）。
- 宁可严格，不要宽松。

输出要求：只输出一个 JSON 对象，字段为 faithful(bool)、unsupported_claims(字符串数组)、
reasoning(字符串)。不要输出 JSON 以外的任何文字。
参考资料与答案如下："""

CITATION_PROMPT = """你是 RAG 引用审核员。答案中的 [n] 表示它引用了第 n 条参考资料。

判定规则：
- 逐个检查答案出现的引用编号 n：它是否存在（n 是否在资料数量范围内）？
  它所指的那条资料**是否真的支持**该句陈述？
- 不存在、或不支持的编号，放进 invalid_citations。
- 若答案一个引用都没有，且答案中含事实性陈述，则 all_supported=false 并说明。

输出要求：只输出一个 JSON 对象，字段为 checked_citations(整数数组)、invalid_citations(整数数组)、
all_supported(bool)、problems(字符串数组)、reasoning(字符串)。不要输出 JSON 以外的任何文字。
参考资料与答案如下："""

ANSWERABILITY_PROMPT = """你是知识库覆盖度审核员。请判断：**仅凭**下面给出的「参考资料」，能否**完整且准确**地回答用户的「问题」。

判定规则：
- 只看参考资料里是否包含回答问题所需的**全部**事实（数字、期限、条件、步骤、例外）。
- 只要有关键信息点在参考资料中找不到，就判 answerable=false，并把缺失的信息点列进 missing。
- 不要使用你自己的知识去「补全」参考资料没有的内容；资料里没有就是没有。
- 如果参考资料为空，或与问题完全无关，直接 answerable=false。

输出要求：只输出一个 JSON 对象，字段为 answerable(bool)、missing(字符串数组)、
reasoning(字符串)。不要输出 JSON 以外的任何文字。
参考资料与问题如下："""


def _format_payload(question: str, answer: str, hits: list) -> str:
    from .generate import build_context_block

    return (
        f"{build_context_block(hits)}\n\n"
        f"---\n用户问题：{question}\n\n答案：{answer}\n"
    )


def _format_question_payload(question: str, hits: list) -> str:
    """可答性裁判的载荷：只有问题 + 参考资料，**没有答案**。"""
    from .generate import build_context_block

    body = build_context_block(hits) if hits else "（无参考资料）"
    return f"{body}\n\n---\n用户问题：{question}\n"


def _structured(llm, schema, method: str):
    """把模型包成「结构化输出 + 重试」。method 见 `RAG_JUDGE_METHOD`。"""
    wrapped = llm.with_structured_output(schema, method=method)
    try:
        return wrapped.with_retry(stop_after_attempt=3)
    except AttributeError:  # 极端情况下 without_retry 不可用，退化为不重试
        return wrapped


def build_judges(settings):
    """构造 (忠实度裁判, 引用裁判)，返回的是**即用型可调用对象** `fn(question, answer, hits)`。

    为什么返回闭包而不是裸 Runnable：
    调用方（evalkit）只关心「给我问题/答案/资料，还我一个判定」，
    不该知道 judge 内部是 LangChain Runnable、也不该自己拼 system/user 消息。
    把 Runnable 收进闭包，形成稳定的应用层签名。
    方法可用 `RAG_JUDGE_METHOD` 切换 json_mode / function_calling。
    """
    from .generate import build_llm

    base = build_llm(settings)
    method = os.environ.get("RAG_JUDGE_METHOD", "json_mode").strip() or "json_mode"
    faith_runnable = _structured(base, FaithfulnessVerdict, method)
    cite_runnable = _structured(base, CitationVerdict, method)

    def judge_faith(question: str, answer: str, hits: list) -> FaithfulnessVerdict:
        return judge_faithfulness(faith_runnable, question, answer, hits)

    def judge_cite(question: str, answer: str, hits: list) -> CitationVerdict:
        return judge_citation(cite_runnable, question, answer, hits)

    return judge_faith, judge_cite


def build_answerability_judge(settings):
    """构造「可答性裁判」：`fn(question, hits) -> AnswerabilityVerdict`。

    与 `build_judges` 分开，是因为签名不同——它**不吃 answer**，只吃 question + 当前参考资料。
    用途：缺口闭环里「补料后重判能否作答」（见 `liverag.gaps.review_gaps`）。
    """
    from .generate import build_llm

    base = build_llm(settings)
    method = os.environ.get("RAG_JUDGE_METHOD", "json_mode").strip() or "json_mode"
    runnable = _structured(base, AnswerabilityVerdict, method)

    def judge(question: str, hits: list) -> AnswerabilityVerdict:
        return judge_answerability(runnable, question, hits)

    return judge


def judge_faithfulness(judge, question: str, answer: str, hits: list) -> FaithfulnessVerdict:
    payload = _format_payload(question, answer, hits)
    return judge.invoke(
        [
            {"role": "system", "content": FAITHFULNESS_PROMPT},
            {"role": "user", "content": payload},
        ]
    )


def judge_citation(judge, question: str, answer: str, hits: list) -> CitationVerdict:
    payload = _format_payload(question, answer, hits)
    return judge.invoke(
        [
            {"role": "system", "content": CITATION_PROMPT},
            {"role": "user", "content": payload},
        ]
    )


def judge_answerability(judge, question: str, hits: list) -> AnswerabilityVerdict:
    payload = _format_question_payload(question, hits)
    return judge.invoke(
        [
            {"role": "system", "content": ANSWERABILITY_PROMPT},
            {"role": "user", "content": payload},
        ]
    )
