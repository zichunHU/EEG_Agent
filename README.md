# EEG Agent

面向 EEG 实验材料与既有统计结果的受控自主 Web Agent。当前版本专注于
Agent harness：模型规划、项目内 Skills、工具权限、运行恢复、实时轨迹、
MATLAB/EEGLAB 检查、受控连续数据预处理和 Markdown 产物。RAG、视觉分析、PDF 与微调保留
清晰的能力状态，但尚不提供伪实现。

## 当前能力

- `Planner → Skill Activation / Permission → Tool → Observation → Verifier` 闭环。
- SQLite 持久化 Run、步骤、事件、授权、用户追问、上传和 Artifact。
- OpenAI-compatible 模型适配器，可连接 DeepSeek、Qwen、vLLM 或 SGLang。
- 五个仅位于本项目 `skills/` 的 Web Agent Skill；不会读取全局 Codex/Claude Skills。
- CSV、TSV、XLSX、JSON 统计结果标准化，并生成可追溯 JSON Artifact。
- 通过固定 MATLAB 入口检查 `.set/.fdt` 与 `.vhdr/.vmrk/.eeg` 数据集，并可在每次确认后
  以 `continuous-qc-v1` 生成可追溯的连续 EEG 派生版本。
- React Web UI：创建 Run、上传、SSE 轨迹、授权、追问、Skills 和 Artifact 下载。

## 初始化

需要 Python 3.12、uv、Node.js、pnpm。Python 与前端依赖分别由 `uv.lock` 和
`frontend/pnpm-lock.yaml` 固定。

```bash
cp .env.example .env
uv sync --all-groups
pnpm --dir frontend install --frozen-lockfile
```

默认使用确定性 Mock 模型。接入通用模型时配置：

```dotenv
EEG_AGENT_MODEL_PROVIDER=openai_compatible
EEG_AGENT_MODEL_BASE_URL=https://your-endpoint.example/v1
EEG_AGENT_MODEL_API_KEY=your-key
EEG_AGENT_MODEL_NAME=your-model-id
```

模型名完全由服务商决定；示例中的 DeepSeek V4 不被写死在代码中。
也可以在网页的“模型与能力”页面直接添加 OpenAI-compatible API。网页配置只在
当前后端进程的内存中生效，API Key 不会被接口回显或写入数据库；服务重启后恢复
环境变量配置（若未配置则使用 Mock）。

MATLAB/EEGLAB 配置：

```dotenv
EEG_AGENT_MATLAB_EXECUTABLE=/Applications/MATLAB_R2025b.app/bin/matlab
EEG_AGENT_EEGLAB_ROOT=/absolute/path/to/eeglab2026.0.0
EEG_AGENT_CLEANRAWDATA_ROOT=/absolute/path/to/eeglab/plugins/clean_rawdata2.91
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
