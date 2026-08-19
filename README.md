# EEG Agent

## 通用 EEG 工作台

当前工作流为“数据检查 → 推荐配置 → 连续预处理 → ICA → Epoch → ERP/TFR → 报告”。
系统不会生成 AI4UI 示例配置；`recommend_analysis_config` 根据实验说明和实际数据给出逐项
建议、依据、置信度与备选项，用户确认后才进入下一阶段。审阅 API：

- `GET /api/runs/{run_id}/reviews/pending`
- `POST /api/runs/{run_id}/reviews/{review_id}`

完整设计、证据优先级、视觉授权与禁止猜测项见
[`docs/adr/0004-staged-eeg-workbench.md`](docs/adr/0004-staged-eeg-workbench.md)。

面向 EEG 实验材料与既有统计结果的受控自主 Web Agent。当前版本专注于
Agent harness：模型规划、项目内 Skills、工具权限、运行恢复、实时轨迹、
MATLAB/EEGLAB 分阶段处理、真实多模态 QC、ERP/TFR/统计和证据绑定 Markdown 产物。
RAG 已作为只读文献证据能力接入；PDF 与微调仍保持明确的 unavailable 状态，不提供伪实现。

## 当前能力

- `Planner → Skill Activation / Permission → Tool → Observation → Verifier` 闭环。
- 报告解释前由独立 LLM query planner 根据当前真实 ERP/TFR/行为结果自主选择少量 `rag_retrieve`；runtime 不再固定指定“2 个 ERP + 1 个 TFR”或写死关键词。
- RAG 每 Run 最多 10 次后端调用；普通解释使用 `fast` 跳过 GraphRAG，复杂关系/多跳问题由 Agent 选择 `graphrag`。
- SQLite 持久化 Run、步骤、事件、授权、用户追问、上传和 Artifact。
- 通用 OpenAI-compatible Provider：可在网页保存、测试并切换多个 Chat Completions
  配置，也可使用无鉴权的 Ollama、LM Studio 等本地服务。
- 六个仅位于本项目 `skills/` 的 Web Agent Skill（含 `literature-evidence`）；不会读取全局 Codex/Claude Skills。
- CSV、TSV、XLSX、JSON 统计结果标准化，并生成可追溯 JSON Artifact。
- 通过固定 MATLAB action 入口完成裁剪/合并、FIR、重参考、坏通道、可选 ASR、秩感知
  扩展 Infomax、ICLabel、epoch 和 `newtimef` ERSP/ITC。
- 行为、ERP、差异波、ROI 统计、Cohen’s d、bootstrap 与被试内探索性置换均输出结构化
  结果和 QC 图。
- React Web UI：推荐配置、四阶段科学审阅、ICA/坏 epoch 候选、版本链、视觉授权和下载。
- 基于 MNE、SciPy、NumPy 的真实 EEG 浏览链路：读取 CNT、EDF、BrainVision VHDR、
  EEGLAB SET 和 MAT，返回
  通道名、采样率、记录时长以及指定时间窗的 `channels × samples` 原始信号。


## RAG 报告解释

启用 RAG：

```dotenv
EEG_AGENT_RAG_ENABLED=true
EEG_AGENT_RAG_TRANSPORT=local
EEG_AGENT_RAG_MAX_CALLS_PER_RUN=10
EEG_AGENT_RAG_REPORT_QUERY_LIMIT=3
```

完成行为/ERP/TFR 分析后，报告边界只保留“至少有一次文献检索尝试”的证据门禁。真正的
检索主题不再由 runtime 的 deterministic 模板生成，而是新增一次结构化 LLM query-planning 调用：
模型直接查看当前 Run 的真实范式、condition、ERP/TFR/行为结果和已有 RAG 证据，然后决定
“现在是否还需要检索；如果需要，下一条 query 是什么、`top_k`、`fast/graphrag` 以及可选的
focus condition/component/band”。`EEG_AGENT_RAG_REPORT_QUERY_LIMIT` 仍可在 1–4 之间配置，
默认 3，但现在表示 **LLM 报告边界检索的最大次数**，不是必须执行的固定主题数；第一次尝试后，
LLM 可以在证据已经足够时提前停止。所有 RAG 调用仍与 `verify_claim` 共用每 Run 10 次预算。

runtime 不改写 LLM 生成的 query，只做三件事：阻止重复 query、限制报告边界次数、校验 LLM
给出的 focus ID 是否真实存在于当前 Run。若 LLM 填了不存在的 condition/component/band，该 focus
会被丢弃，但 query 文本保持原样。这样既保留模型的语义检索能力，又不会让幻觉 ID 污染
`RunAnalysisContext`。内部范式/条件 ID 仍会在 RAG context/query-understanding 层获得文献常用 alias
（例如 `sub03-ui` → UI/HCI/interface design，`semantic_error` → semantic violation/incongruity），
因此 LLM 可以使用自然科学术语，底层 RAG 仍能结合当前 Run 语义扩展召回。

普通单一证据问题优先 `retrieval_strategy=fast`。Fast 路径保留核心 RAG：查询规范化/少量 query
variant → Dense + SQLite FTS 并行召回 → RRF 融合 → 小候选池 → reranker → citation/evidence
bundle；它不会为 GraphRAG 查询 passage→entity seed，也不会执行属性图遍历。候选去重仍使用
有界 token-shingle 重叠判断。只有当 LLM 判断问题确实需要成分、条件、范式、机制、脑区或方法
之间的复杂关系/多跳推理时才选择 `retrieval_strategy=graphrag`。多个 LLM-selected query 若命中
同一论文的不同 passage，原始证据仍完整保留，报告侧 citation 按 source 归一和去重。

RAG 返回原文只作为模型的证据输入。最终报告要求模型自行组织成段解释，不能照搬 passage；
报告侧的 `rag_evidence_*.json` 会去除 passage/assertion 原文，只保留状态、引用与质量信号，
完整原始证据另存为 `rag_raw_evidence_*.json`。若 RAG 超时、不可用、返回 `not_ready` 或超过
10 次预算，报告继续生成并明确标出实际失败原因。失败/跳过的 `verify_claim` 也会写入
`rag_claim_check_*.json`，因此最终报告不会因为模型遗漏而丢失 RAG 失败原因。后续 RAG
上下文优先读取当前 Run 的 ERP/TFR/行为/统计/QC 结果，并排除既有 RAG/report artifact，
避免多次检索后产生自引用漂移。

### HTTP Sidecar（默认 8020）

HTTP 模式使用一份共享 token 连接 Agent 与只读 RAG sidecar：

```dotenv
EEG_AGENT_RAG_ENABLED=true
EEG_AGENT_RAG_TRANSPORT=http
EEG_AGENT_RAG_API_BASE_URL=http://127.0.0.1:8020
EEG_AGENT_RAG_API_SHARED_TOKEN=replace-with-a-long-random-secret
EEG_AGENT_RAG_API_HOST=127.0.0.1
EEG_AGENT_RAG_API_PORT=8020
EEG_AGENT_RAG_API_AUTHENTICATION_MODE=shared_token
```

`EEG_AGENT_RAG_API_SHARED_TOKEN` 在 Agent 和 sidecar 中必须完全一致，且 shared-token 模式下
不能为空。分别启动：

```bash
uv run eeg-agent-rag
uv run eeg-agent serve
```

诊断接口：

```text
GET  http://127.0.0.1:8020/health/live
GET  http://127.0.0.1:8020/health/ready
GET  http://127.0.0.1:8010/api/rag/status
POST http://127.0.0.1:8010/api/rag/test-retrieve
```

`/api/rag/test-retrieve` 不是模拟成功接口：它直接调用 Agent 当前配置的 `RagClient`。HTTP
模式会实际经过 `X-RAG-Token → :8020/v1/retrieve`；local 模式则直接经过
`LocalRagClient → RagService.retrieve()`，因此同一接口可用于验证两种部署方式。

## 初始化

需要 Python 3.12、uv、Node.js、pnpm。Python 与前端依赖分别由 `uv.lock` 和
`frontend/pnpm-lock.yaml` 固定。

```bash
cp .env.example .env
uv sync --all-groups
pnpm --dir frontend install --frozen-lockfile
```

默认使用确定性的本地 Mock。启动后可在“模型与项目能力”页面新增 OpenAI-compatible
配置；也可用下列通用环境变量为首次启动创建一个配置：

```dotenv
EEG_AGENT_MODEL_PROVIDER=openai_compatible
EEG_AGENT_MODEL_API_KEY=your-key
EEG_AGENT_MODEL_BASE_URL=https://api.openai.com/v1
EEG_AGENT_MODEL_NAME=gpt-4.1-mini
EEG_AGENT_MODEL_TEMPERATURE=0.2
EEG_AGENT_MODEL_MAX_TOKENS=8000
```

网页支持多个配置、自由模型 ID、`GET /models` 模型发现、真实连接测试及独立激活。
声明 image 输入的 Profile 必须识别本地生成的红底蓝方块测试图，成功后才记录为 verified。
API Key 可选且不会经接口回显；配置以权限 `0600` 写入忽略版本控制的
`.data/model-profiles.json`。旧 DeepSeek 环境变量仅在配置文件不存在时读取一次并导入为
“现有环境配置”，不会修改原 `.env`。

验证某个 Run 的实际模型调用（不返回提示词、模型输出或 Key）：

```text
GET /api/model-profiles
GET /api/runs/{run_id}/model-usage
```

第一条只返回脱敏配置和当前 `mock` / `openai_compatible` 运行时；第二条返回该 Run 的
`model.invoked` 审计事件，包含配置标识、模型及 `planner`、`report_authoring` 或
`verifier` 阶段。历史页可单条、批量或全部永久删除运行记录及对应工作区。

MATLAB/EEGLAB 配置：

```dotenv
# 可省略 MATLAB 路径；程序会通过 PATH 自动查找 matlab / matlab.exe
EEG_AGENT_MATLAB_EXECUTABLE=C:\Program Files\MATLAB\R2025b\bin\matlab.exe
EEG_AGENT_EEGLAB_ROOT=C:\absolute\path\to\eeglab2026.0.0
EEG_AGENT_CLEAN_RAWDATA_ROOT=C:\absolute\path\to\eeglab\plugins\clean_rawdata
# ICA-only working copy; analysis/ERP/TFR datasets keep their original sampling rate.
EEG_AGENT_ICA_RESAMPLE_RATE=250
```

检查环境：

```bash
uv run eeg-agent doctor
```

`doctor` 不读取用户数据；在静态路径检查通过后，它只运行固定 MATLAB 探针来确认
`pop_eegfiltnew` 和 Signal Processing Toolbox 是否可用。

## 运行

开发时使用两个终端：

```bash
uv run eeg-agent serve
pnpm --dir frontend dev
```

打开 `http://127.0.0.1:5173`。后端 API 位于 `http://127.0.0.1:8010`。

生产式本机演示先构建前端，FastAPI 会自动提供 `frontend/dist`：

```bash
pnpm --dir frontend build
uv run eeg-agent serve
```

打开 `http://127.0.0.1:8010`。

## 测试真实 EEG 波形

1. 打开“数据上传”，选择 `.cnt`、`.edf`、`.set`、`.mat` 或 `.vhdr` 文件。若 EEGLAB SET
   使用外置数据，同时选择对应的 `.fdt`；BrainVision 数据需同时选择 `.vhdr`、`.vmrk`
   和 `.eeg`。
2. 等待右侧显示后端读取的通道数、采样率和记录时长，然后进入“分析工作台”。
3. 切换到“信号分析”，可查看全部真实通道，或选择单个电极；使用时间窗控件浏览前后区段，
   使用 `− / +` 调整振幅缩放。后端始终以 `µV` 返回数据。

MAT 没有统一 EEG schema。解析器会优先识别 `data/eeg/signal/signals/raw/x` 信号键，
`channel_names/ch_names/channels/labels/chanlocs` 通道键，以及
`sampling_rate/sample_rate/sfreq/srate/fs` 采样率键；二维矩阵可为
`channels × samples` 或 `samples × channels`。MATLAB v7.3/HDF5 和 v7.2 文件均支持；
未声明单位时按 `µV` 解释，建议在 `unit` 或 `units` 中明确写入 `V`、`mV`、`µV` 或 `nV`。

波形 API 使用上传后返回的 Run 和文件标识：

```text
GET /api/eeg/info?run_id=run_...&file_id=file_...
GET /api/eeg/raw?run_id=run_...&file_id=file_...&start=0&end=10
GET /api/eeg/raw?run_id=run_...&file_id=file_...&start=10&end=20&channels=Fp1&channels=Cz
```

默认单次最多读取 60 秒、返回 500 万个数值，可通过
`EEG_AGENT_EEG_MAX_WINDOW_SECONDS` 与 `EEG_AGENT_EEG_MAX_RESPONSE_VALUES` 调整。

## 质量门禁

```bash
uv lock --check
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
pnpm --dir frontend build
```

Pytest 分支覆盖率门禁为 90%。需要真实 MATLAB 许可的测试使用 `matlab` marker；
默认测试以假的 MATLAB 可执行文件验证固定命令、路径与失败语义。配置好 MATLAB、EEGLAB 和
Clean Rawdata 后，可显式运行 `EEG_AGENT_RUN_MATLAB_INTEGRATION=1 uv run pytest -m matlab`；它会
构造带平线坏通道和坐标的合成连续数据，而不会自动安装或更新本机依赖。

## 安全与范围

- 本版本只绑定 localhost，面向本机单用户和单 Uvicorn worker。
- 上传文件始终是不可信数据；Skill 是可信项目指南，Tool 才能产生副作用。
- MATLAB 工具只能调用项目内固定 action，模型不能提交任意代码。
- Clean Rawdata 通过入口函数与关键参数 feature probe 验证；官方 2.11 是受支持版本。
- recording、continuous、ICA、epoch 门禁分别校验批准、proposal hash 和父数据版本；
  候选默认不剔除。
- 原始 EEG 只读；预处理在隔离暂存目录完成并验证源包哈希，所有输出写入独立 Run 的
  不可覆盖 `artifacts/` 派生版本。
- Planner 每轮最多收到当前 Run 最新选中的四张 QC 图；发送前必须有匹配当前 Profile 与
  来源类型的 Run 级授权，切换 Profile 后旧授权失效。
- 原始实现和 Claude Code 快照以源码归档保存在 `references/`，不参与运行或测试。

架构与状态机见 [docs/architecture.md](docs/architecture.md)，领域术语见
[CONTEXT.md](CONTEXT.md)。
