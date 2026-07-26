# EEG Agent

面向 EEG 实验材料与既有统计结果的受控自主 Web Agent。当前版本专注于
Agent harness：模型规划、项目内 Skills、工具权限、运行恢复、实时轨迹、
MATLAB/EEGLAB 检查、受控连续数据预处理和 Markdown 产物。RAG、视觉分析、PDF 与微调保留
清晰的能力状态，但尚不提供伪实现。

## 当前能力

- `Planner → Skill Activation / Permission → Tool → Observation → Verifier` 闭环。
- SQLite 持久化 Run、步骤、事件、授权、用户追问、上传和 Artifact。
- 通用 OpenAI-compatible Provider：可在网页保存、测试并切换多个 Chat Completions
  配置，也可使用无鉴权的 Ollama、LM Studio 等本地服务。
- 五个仅位于本项目 `skills/` 的 Web Agent Skill；不会读取全局 Codex/Claude Skills。
- CSV、TSV、XLSX、JSON 统计结果标准化，并生成可追溯 JSON Artifact。
- 通过固定 MATLAB 入口检查 `.set/.fdt` 与 `.vhdr/.vmrk/.eeg` 数据集，并可在每次确认后
  以 `continuous-qc-v1` 生成可追溯的连续 EEG 派生版本。
- React Web UI：创建 Run、上传、SSE 轨迹、授权、追问、Skills 和 Artifact 下载。
- 基于 MNE、SciPy、NumPy 的真实 EEG 浏览链路：读取 CNT、EDF、BrainVision VHDR、
  EEGLAB SET 和 MAT，返回
  通道名、采样率、记录时长以及指定时间窗的 `channels × samples` 原始信号。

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
EEG_AGENT_MATLAB_EXECUTABLE=/Applications/MATLAB_R2025b.app/bin/matlab
EEG_AGENT_EEGLAB_ROOT=/absolute/path/to/eeglab2026.0.0
EEG_AGENT_CLEAN_RAWDATA_ROOT=/absolute/path/to/eeglab/plugins/clean_rawdata2.91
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
- MATLAB 工具只能调用项目内固定的检查或预处理入口，模型不能提交任意代码。
- `continuous-qc-v1` 先要求同一数据集的成功检查，并且每次执行都重新确认；它只做
  1–45 Hz 内 FIR 滤波、坏通道处理/插值与重参考，明确不做 ASR、删窗、ICA、epoch、ERP 或时频分析。
- 原始 EEG 只读；预处理在隔离暂存目录完成并验证源包哈希，所有输出写入独立 Run 的
  不可覆盖 `artifacts/` 派生版本。
- 图片只作为附件保留，当前不调用视觉模型。
- 原始实现和 Claude Code 快照以源码归档保存在 `references/`，不参与运行或测试。

架构与状态机见 [docs/architecture.md](docs/architecture.md)，领域术语见
[CONTEXT.md](CONTEXT.md)。
