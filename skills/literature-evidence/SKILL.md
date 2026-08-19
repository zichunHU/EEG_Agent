---
name: literature-evidence
description: Retrieve and verify traceable EEG literature evidence with the optional RAG subsystem without changing observed EEG results or analysis artifacts.
allowed-tools:
  - rag_retrieve
  - verify_claim
---

# 文献证据 RAG

把 RAG 作为独立、只读的证据增强能力使用。RAG 只负责为报告解释提供可追溯的专业文献背景，
不得生成、替换或改写当前 Run 的 ERP/TFR/行为统计，也不得改变 EEG DatasetVersion、
ReviewDecision、MATLAB action 或任何分析参数。

- `evidence_mode=disabled` 时不得调用 RAG。除此之外，只要已经成功完成
  `analyze_behavior`、`analyze_erp` 或 `analyze_tfr`，在进入报告撰写/最终组装之前必须至少
  尝试一次 `rag_retrieve`。这一次只硬约束“必须有文献检索尝试”，**不硬编码检索主题**。
- 报告边界由独立的 LLM query planner 读取当前 Run 的真实范式、condition、ERP/TFR/行为结果，
  自主决定下一条 query、`top_k`、`fast/graphrag` 以及可选 focus。runtime 只校验 focus ID
  是否确实存在于当前 Run，并负责去重和预算，不允许用固定“2 个 ERP + 1 个 TFR”模板替代 LLM。
- 首次报告解释检索通常使用 `retrieval_strategy=fast`。该模式明确跳过 GraphRAG，以减少
  延迟，适合成分/频段含义、单一方法学背景、直接条件解释等普通问题；如果第一条本身就是
  真正的多跳关系问题，LLM 也可以直接选择 `graphrag`。
- 只有当问题需要复杂关系或多跳关系时才使用 `retrieval_strategy=graphrag`，例如需要联合
  推理 ERP/TFR 成分、实验条件、范式、认知机制、脑区和方法之间的关系。不要为了“更详细”
  而无条件启用 GraphRAG。
- 完成强制的一次报告前检索后，LLM query planner 可以继续选择新的互补检索，也可以在
  证据已经覆盖关键解释问题时提前停止；配置的 report query limit 是上限而不是目标次数。
  `verify_claim` 仍由 Planner/LLM 根据结论重要性决定。整个 Run 的 RAG 后端调用预算最多为 10 次，
  `rag_retrieve` 与 `verify_claim` 共享该预算。
- 超过预算、超时、依赖不可用、`not_ready`、条件不匹配或其他 RAG 失败都不是分析/报告
  生成失败条件；不得循环重试直到成功。必须在最终报告的文献解释/局限部分明确写出实际
  失败原因，并降低或删除无法由文献支持的机制性结论。
- 常规文件读取、采样率/通道数、预处理执行记录和当前 Run 的数值复述不触发额外 RAG。
- `verify_claim` 仅用于重要的因果、机制、缺失性或宽泛泛化主张；其失败同样只降低证据
  置信度，不得让报告失败。
- 检查 `rag_status`、`warnings`、`condition_match`、`degraded_components`、
  `aspect_coverage` 和 citation 完整性。HTTP 200 本身不代表证据充分。
- RAG 返回的 passage/excerpt 只是证据输入，不是报告文案。不得逐句照搬、拼接或轻度改写
  RAG 原文；必须由 LLM 结合当前 Run 的真实 ERP/TFR/行为结果重新组织为自然、连续的成段
  文字，并清楚区分“当前数据观察”与“文献支持的解释”。
- 不得编造 citation ID、DOI、标题、来源或 locator。引用只用于专业背景解释；当前 Run 的
  统计事实仍以结构化 artifact 为准。
