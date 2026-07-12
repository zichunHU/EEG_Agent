# 面向 EEG 实验结果分析的自主工具型 Agent 落地方案

## 1. 方案定位

本落地方案用于指导项目实际开发。与简洁计划书不同，本文件重点说明系统如何实现、模块如何拆分、数据如何流动、工具如何注册、权限如何控制，以及如何评测“AI 自主接管流程”的能力。

项目核心不是固定工作流，而是一个受控的自主工具 Agent。用户给出 EEG 实验目标、实验材料、数据文件、图表或统计摘要后，Agent 读取当前状态和工具列表，自己决定下一步要做什么。例如，它可以先读取 EEG 文件，也可以先检索 P300/N2/N400 的专业知识，也可以先向用户追问缺失条件标签，还可以先生成报告草稿再调用 Verifier 检查证据是否足够。

系统只固定以下边界：

- 用户目标：本次分析要解决什么 EEG 实验问题。
- 工具注册表：Agent 可以调用哪些工具，每个工具需要什么输入，返回什么输出。
- 权限规则：哪些操作可以自动执行，哪些必须经过用户确认。
- 运行状态：记录已经做过什么、得到什么证据、生成了哪些产物。
- 验收标准：报告是否结构完整、结论是否有证据、是否需要继续行动。

这使项目更接近 Claude Code 这类自主工具 Agent，而不是传统的“输入后按固定节点跑完”的分析流水线。

## 2. 总体架构

系统采用 React/TypeScript 前端和 Python/FastAPI 后端。前端负责交互和展示，后端负责 Agent 自主决策、工具执行和报告产物生成。

```mermaid
flowchart TB
    U["用户"] --> FE["React/TypeScript 前端"]
    FE --> API["FastAPI 后端"]
    API --> AG["Autonomous Agent Runtime"]
    AG --> PL["Planner"]
    AG --> PM["PermissionManager"]
    AG --> TE["ToolExecutor"]
    AG --> VF["Verifier"]
    AG --> MEM["RunMemory / Transcript"]
    TE --> EEG["MNE EEG Tools"]
    TE --> RAG["LlamaIndex GraphRAG"]
    TE --> LLM["Qwen3.6 / Student Model API"]
    TE --> FS["File / Command Tools"]
    TE --> REP["Markdown + LaTeX Report"]
    API --> STORE["Artifacts / Reports / Logs"]
```

前端不承担 Agent 决策。它只负责展示任务、上传文件、显示执行轨迹、处理权限请求、展示报告预览和下载 PDF。Agent 核心放在 Python 后端，因为 MNE、LlamaIndex、Qdrant、LaTeX 调用和模型服务集成都更适合 Python 生态。

## 3. 自主 Agent 运行时

### 3.1 核心循环

Agent 运行时采用 `Planner -> PermissionManager -> ToolExecutor -> Observation -> Verifier` 循环。

1. `Planner` 读取用户目标、当前状态、已有证据、文件列表、工具列表和历史轨迹，输出下一步计划。
2. `PermissionManager` 根据工具类型、输入参数和权限策略判断是否允许执行。
3. `ToolExecutor` 调用具体工具，得到结构化 observation。
4. `RunMemory` 记录计划、工具调用、权限结果、工具输出、错误和产物。
5. `Verifier` 判断任务是否完成、是否需要继续、是否缺少证据、是否需要追问用户。

这个循环可以运行到以下状态之一：

- `completed`：报告已经满足验收标准。
- `need_user_input`：缺少用户必须补充的信息。
- `need_permission`：下一步涉及高风险操作，需要用户确认。
- `failed`：工具多次失败或输入无法处理。
- `max_turns_reached`：达到最大轮数，输出当前可用结果和未完成原因。

### 3.2 Planner 输出格式

Planner 每轮输出结构化计划，而不是直接生成长篇文本：

```json
{
  "thought": "当前缺少条件标签和事件映射，直接预处理可能无法得到ERP分组。",
  "next_action": "ask_user",
  "tool_name": "ask_user",
  "tool_input": {
    "question": "请提供事件编号与实验条件的对应关系，例如 1=congruent, 2=incongruent。"
  },
  "expected_observation": "获得条件标签后可继续进行epoch划分和ERP摘要。",
  "risk_level": "low"
}
```

如果材料已经足够，Planner 可以选择 `eeg_preprocess`、`rag_retrieve`、`analyze_with_model`、`render_report` 等工具。如果发现报告中某个结论缺少证据，可以选择补充 RAG 检索，而不是直接输出最终报告。

### 3.3 Verifier 验收标准

Verifier 不负责重新写报告，而是判断当前结果是否可信。它检查：

- 报告是否包含实验目的、方法、结果、成分解释、条件差异、讨论和局限。
- 关键 EEG 解释是否绑定用户结果或 RAG 证据。
- 是否把不显著结果错误写成显著差异。
- 是否在没有证据时过度解释脑区或认知机制。
- 是否仍缺少事件映射、条件标签、时间窗、统计方法等关键输入。
- 是否已经生成 Markdown 和 PDF 所需产物。

Verifier 输出 `continue`、`complete`、`ask_user` 或 `revise`。

## 4. 工具注册表设计

工具注册表参考 Claude Code 的 Tool 思想：每个工具是独立模块，具有名称、说明、输入 schema、输出 schema、权限等级、结果大小限制和执行函数。Agent 不能调用未注册工具。

### 4.1 ToolSpec

```json
{
  "name": "rag_retrieve",
  "description": "检索EEG知识库，返回ERP成分、脑区、范式、统计方法相关证据。",
  "input_schema": {
    "query": "string",
    "top_k": "integer",
    "filters": "object"
  },
  "output_schema": {
    "evidence": "array",
    "graph_relations": "array",
    "citations": "array"
  },
  "permission_level": "auto",
  "max_result_size": 20000
}
```

### 4.2 EEG 领域工具

| 工具名 | 功能 | 权限 |
| --- | --- | --- |
| `inspect_eeg_file` | 读取 EEG 文件元信息，如采样率、通道数、时长、事件数量 | 自动允许 |
| `validate_event_mapping` | 检查事件编号与条件标签是否完整 | 自动允许 |
| `eeg_preprocess` | 执行基础滤波、重参考、epoch 划分和 baseline | 可配置允许 |
| `compute_erp_summary` | 计算 ERP 均值、时间窗摘要和条件差异 | 可配置允许 |
| `compute_tfr_summary` | 计算简单时频能量摘要 | 可配置允许 |
| `plot_eeg_artifacts` | 生成 ERP/TFR/拓扑图等图表 | 可配置允许 |
| `parse_result_table` | 解析用户上传的统计表或文本结果 | 自动允许 |

这些工具不是固定顺序。若用户只上传了统计结果而没有原始 EEG 文件，Agent 可以跳过 MNE 预处理，直接进入 RAG 检索和报告解释。若用户上传原始数据但缺少事件映射，Agent 应先追问或检查文件注释。

### 4.3 RAG 工具

| 工具名 | 功能 | 权限 |
| --- | --- | --- |
| `rag_index_documents` | 导入 EEG 文献、教材、工具文档并构建索引 | 需确认 |
| `rag_retrieve` | 执行混合检索，返回文本证据和图谱关系 | 自动允许 |
| `rag_expand_graph` | 沿 ERP 成分、脑区、范式、机制关系扩展证据 | 自动允许 |
| `rerank_evidence` | 对证据重排、去重和压缩 | 自动允许 |
| `bind_citations` | 将报告结论绑定到证据来源 | 自动允许 |

GraphRAG 使用 LlamaIndex 实现。MVP 阶段可以先使用本地图存储和 Qdrant 向量库；扩展阶段再接入 Neo4j 展示实体关系。

### 4.4 模型与报告工具

| 工具名 | 功能 | 权限 |
| --- | --- | --- |
| `analyze_with_qwen` | 调用 Qwen3.6 生成成分解释、条件差异分析和讨论 | 自动允许 |
| `critique_analysis` | 检查分析草稿是否过度推断或缺少证据 | 自动允许 |
| `write_markdown_report` | 生成结构化 Markdown 报告 | 自动允许 |
| `render_latex_pdf` | 调用 LaTeX 模板生成 PDF | 可配置允许 |
| `export_report_bundle` | 打包 Markdown、PDF、图表和引用证据 | 需确认 |

### 4.5 通用代码与命令工具

为了体现 Claude Code 式工具 Agent，系统保留少量通用工具，但必须受权限控制：

| 工具名 | 功能 | 权限 |
| --- | --- | --- |
| `read_file` | 读取用户上传文件、配置文件或日志 | 自动允许 |
| `list_workspace` | 查看任务目录结构 | 自动允许 |
| `run_script` | 运行预先审核的 Python 脚本 | 需确认 |
| `run_shell_command` | 执行通用命令 | 需确认或禁止 |
| `write_artifact` | 写入报告、图表或中间产物 | 可配置允许 |
| `install_dependency` | 安装依赖 | 需确认 |

默认不允许删除原始文件、覆盖用户上传材料或执行未知来源脚本。

## 5. 权限模型

权限模型是本方案的关键安全边界。Agent 可以自主选择工具，但不代表可以无限制执行。

### 5.1 权限等级

| 等级 | 行为 | 示例 |
| --- | --- | --- |
| `auto` | 自动执行并记录 | RAG 检索、读取元信息、证据重排 |
| `configurable` | 项目配置允许后自动执行 | MNE 预处理、图表生成、PDF 渲染 |
| `confirm` | 必须弹出前端确认 | 写文件、运行脚本、安装依赖、启动长任务 |
| `deny` | 默认禁止或强确认 | 删除文件、覆盖原始数据、上传敏感数据 |

### 5.2 权限请求内容

当 Agent 需要确认时，前端展示：

- 工具名称。
- 具体输入参数。
- 为什么需要这个操作。
- 可能产生的文件或副作用。
- 允许一次、允许本任务、拒绝并要求 Agent 换策略。

用户拒绝后，Agent 不应失败退出，而应重新规划。例如，用户拒绝运行脚本时，Agent 可以改为仅根据已上传统计结果生成报告。

## 6. 前端设计

前端使用 React/TypeScript，重点展示“Agent 正在自主接管流程”的过程。

### 6.1 页面

1. 任务创建页：输入实验目的、范式、条件说明，上传 EEG 文件、统计表和图表。
2. 执行轨迹页：按时间线展示 Planner 计划、工具调用、权限请求、Observation 和 Verifier 判断。
3. 工具面板：展示当前可用工具、权限等级和最近调用结果。
4. 证据面板：展示 RAG 片段、图谱关系、引用来源和相关度。
5. 报告预览页：展示 Markdown 报告、图表、引用和警告。
6. 导出页：下载 PDF、Markdown、图表和任务日志。
7. 评测页：展示任务完成率、报告评分和不同方案对比。

### 6.2 交互重点

前端不只是上传文件和下载报告，还要让用户看见 Agent 的决策过程。例如：

- “我发现缺少事件编号与条件标签，因此先询问用户。”
- “我已检索 N2 与冲突监控相关证据，准备解释前额-中央区差异。”
- “当前统计结果不足以支持脑区机制结论，建议标记为谨慎解释。”
- “生成 PDF 需要写入报告文件，请确认。”

这类可解释轨迹是项目答辩的重要展示点。

## 7. 后端 API 草案

### 7.1 任务接口

| 接口 | 方法 | 功能 |
| --- | --- | --- |
| `/api/runs` | POST | 创建一次 EEG 分析任务 |
| `/api/runs/{run_id}` | GET | 获取任务状态、目标和产物 |
| `/api/runs/{run_id}/continue` | POST | 让 Agent 继续自主执行一轮或多轮 |
| `/api/runs/{run_id}/events` | GET | 流式返回执行轨迹 |
| `/api/runs/{run_id}/artifacts` | GET | 获取图表、报告、证据和日志 |

### 7.2 权限接口

| 接口 | 方法 | 功能 |
| --- | --- | --- |
| `/api/permissions/{request_id}` | POST | 批准或拒绝某个工具调用 |
| `/api/tools` | GET | 获取工具注册表和权限等级 |
| `/api/tools/{tool_name}` | GET | 查看某个工具 schema 和说明 |

### 7.3 数据接口

| 接口 | 方法 | 功能 |
| --- | --- | --- |
| `/api/uploads` | POST | 上传 EEG 文件、统计表、图片或文档 |
| `/api/rag/index` | POST | 构建或更新知识库索引 |
| `/api/rag/retrieve` | POST | 手动测试 RAG 检索 |
| `/api/report/pdf` | POST | 手动渲染报告 PDF |

## 8. 核心数据结构

### 8.1 RunGoal

```json
{
  "goal": "解释Flanker任务中不一致条件相较一致条件的N2差异，并生成实验报告。",
  "audience": "课程实验报告",
  "constraints": {
    "language": "zh-CN",
    "report_format": "markdown_and_pdf",
    "avoid_overclaiming": true
  },
  "uploaded_files": ["subject01.set", "stats.xlsx", "erp.png"]
}
```

### 8.2 AgentStep

```json
{
  "step_id": "step_004",
  "plan": "检索N2、冲突监控和前额-中央区分布的证据。",
  "tool_name": "rag_retrieve",
  "tool_input": {
    "query": "N2 conflict monitoring fronto-central Flanker task",
    "top_k": 5
  },
  "permission_decision": "auto_allowed",
  "observation": {
    "evidence_count": 5,
    "top_claim": "N2 is commonly associated with conflict monitoring."
  },
  "next_status": "continue"
}
```

### 8.3 Artifact

```json
{
  "artifact_id": "artifact_report_pdf",
  "type": "pdf",
  "path": "runs/run_001/report.pdf",
  "created_by_step": "step_018",
  "description": "最终实验报告PDF"
}
```

## 9. RAG 知识库落地

RAG 主线采用 LlamaIndex GraphRAG。知识库不是普通文本堆叠，而是围绕 EEG 分析任务组织实体和关系。

### 9.1 知识来源

- ERP 成分教材和综述。
- EEG 实验范式说明，如 Oddball、Flanker、Stroop、Go/No-Go。
- MNE、EEGLAB、FieldTrip 工具文档。
- 课程材料和实验指导书。
- 经典论文中的成分、脑区、时间窗和统计解释。

### 9.2 核心实体

- `ERPComponent`：N100、P200、N2、P300、N400、ERN、LPP。
- `FrequencyBand`：theta、alpha、beta、gamma。
- `BrainRegion`：frontal、central、parietal、occipital、temporal。
- `TimeWindow`：例如 250-350 ms。
- `Paradigm`：Flanker、Oddball、Stroop 等。
- `CognitiveProcess`：注意、冲突监控、工作记忆、语义整合。
- `StatisticalMethod`：t-test、ANOVA、cluster permutation。
- `PaperOrSource`：文献、教材、工具文档。

### 9.3 检索策略

Agent 可根据需要调用不同检索模式：

- 关键词检索：适合精确成分名、范式名。
- 向量检索：适合自然语言问题。
- 图谱扩展：适合从成分扩展到脑区、时间窗、认知机制。
- 重排与压缩：适合最终报告引用。

RAG 工具返回的不只是文本，还要返回来源、分数、适用条件和不确定性提示，便于 Verifier 检查报告是否过度推断。

## 10. 模型与微调落地

主模型为 Qwen3.6-35B-A3B，通过 vLLM 或 SGLang 暴露 OpenAI-compatible API。后端统一使用模型客户端调用，不把模型逻辑写死在工具中。

考虑部署压力，模型路线分两层：

1. 主模型：Qwen3.6-35B-A3B，负责高质量解释、报告生成和复杂案例处理。
2. 学生模型：Qwen3.5-4B 或同系列轻量模型，负责可复现微调实验和低成本演示。

微调数据采用混合构建：

- 人工整理 20-50 条高质量 EEG 解释样例。
- 从课程材料、公开文献和工具文档整理成分解释样例。
- 使用 Qwen3.6 生成候选 instruction 数据。
- 人工审核并去除错误、过度推断和无依据解释。

评测时至少比较：

- Base Qwen3.6。
- Qwen3.6 + GraphRAG。
- 学生模型 LoRA。
- 学生模型 LoRA + GraphRAG。

## 11. EEG 工具落地

MNE 工具只负责基础处理和结构化摘要，不追求一次性覆盖完整科研分析。

MVP 支持：

- 读取 EDF、BDF、FIF、BrainVision、EEGLAB `.set`。
- 查看采样率、通道数、事件数量、时长。
- 基础滤波、重参考、epoch 划分、baseline。
- ERP 平均波形和条件对比图。
- 简单 TFR 摘要。
- 输出 JSON 格式统计摘要。

如果输入不完整，Agent 应自主决定是否追问。例如缺少事件映射时，不应盲目预处理；缺少原始 EEG 文件但已有统计表时，可以直接进入解释和报告生成。

## 12. 报告生成落地

报告生成分为两层：

1. Markdown：用于前端预览和人工修改。
2. LaTeX PDF：用于最终提交和展示。

报告结构建议固定，但内容由 Agent 根据任务材料填充：

- 标题与实验基本信息。
- 实验目的。
- 实验范式与数据说明。
- EEG 数据处理流程。
- ERP/TFR 结果。
- 脑电成分分析。
- 条件差异分析。
- 认知机制讨论。
- 局限与注意事项。
- 引用证据与参考资料。
- 附录：参数、图表、统计表和执行轨迹摘要。

每个关键结论应尽量绑定证据来源。例如“前额-中央 N2 与冲突监控相关”需要来自 RAG 证据或用户提供的课程材料；如果证据不足，应写为谨慎解释。

## 13. 评测方案

新方案的核心评测不只是报告质量，而是 Agent 的自治能力。

### 13.1 自治能力指标

| 指标 | 说明 |
| --- | --- |
| 任务完成率 | 在给定输入下能否自主完成分析并生成报告 |
| 有效工具调用率 | 工具调用是否有助于推进任务 |
| 缺失信息处理 | 能否发现缺少事件映射、条件标签、统计结果等问题 |
| 错误恢复能力 | 工具失败后能否换策略或请求用户确认 |
| 权限合规率 | 高风险操作是否正确请求确认 |

### 13.2 报告质量指标

| 指标 | 说明 |
| --- | --- |
| 成分识别正确性 | 是否正确解释 N2、P300、N400 等成分 |
| 时间窗与脑区解释 | 是否合理结合时间窗和通道分布 |
| 条件差异解释 | 是否正确描述差异方向和显著性 |
| 证据覆盖率 | 关键解释是否有 RAG 或用户结果支持 |
| 幻觉率 | 是否出现无依据、过度确定或错误解释 |
| 可读性 | 是否符合课程实验报告结构 |

### 13.3 案例设置

MVP 先准备 3-5 个案例：

- ERP 显著差异案例。
- TFR 结果解释案例。
- 条件差异不显著案例。
- 只有统计表、没有原始 EEG 文件的案例。
- 缺少事件映射、需要追问用户的案例。

扩展阶段增加到 20-30 个案例，用于完整消融实验。

## 14. 与参考系统的关系

### 14.1 Claude Code

Claude Code 是本项目自主 Agent harness 的主要参考。借鉴点包括：

- 工具具有 schema、说明、权限和结果上限。
- Agent 根据上下文自主选择工具。
- 每次工具调用都记录执行轨迹。
- 高风险操作通过权限系统控制。
- 可以通过子任务或工具扩展能力。

本项目不会直接复制 Claude Code 的 CLI 形态，而是将其思想改造为面向 EEG 分析的 Web Agent。

### 14.2 Hermes

Hermes 在本项目中作为后续扩展参考，主要用于思考实时生理信号采集、外部设备接入和插件式工具扩展。MVP 不把 Hermes 作为主实现，避免项目范围过大。

## 15. 开发优先级

第一优先级是打通自主 Agent 闭环：

1. 创建任务。
2. Agent 读取目标和工具列表。
3. Planner 选择下一步。
4. ToolExecutor 调用 RAG 或报告工具。
5. Verifier 判断继续或完成。
6. 前端展示执行轨迹。

第二优先级是 EEG 与 RAG：

1. MNE 读取和摘要。
2. GraphRAG 检索和引用。
3. Qwen3.6 报告生成。

第三优先级是展示和评测：

1. Markdown 预览。
2. LaTeX PDF。
3. 任务完成率评测。
4. RAG/微调对比。

## 16. 最终交付清单

- 简洁项目计划书。
- 本落地方案。
- Web 演示系统。
- Python 自主 Agent harness。
- 工具注册表与权限模型。
- MNE EEG 工具原型。
- LlamaIndex GraphRAG 知识库。
- Qwen3.6 推理接入方案。
- Qwen3.5-4B 学生模型微调方案。
- Markdown 与 LaTeX 报告模板。
- 3-5 个演示案例。
- 任务完成率和报告质量评测结果。

