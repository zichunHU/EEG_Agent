# EEG Agent Harness Architecture

## Runtime

```mermaid
flowchart LR
    UI["React Web UI"] --> API["FastAPI / SSE"]
    API --> Manager["RunManager"]
    Manager --> Engine["RunEngine"]
    Engine --> Model["OpenAI-compatible Profiles / Mock"]
    Engine --> Skills["Project SkillRegistry"]
    Engine --> Permission["PermissionManager"]
    Engine --> Executor["ToolExecutor"]
    Executor --> Results["Result Table Parser"]
    Executor --> MATLAB["Audited MATLAB Runner"]
    Engine --> Repository["SQLite Repository"]
    Executor --> Workspace["Run Workspace"]
    API --> Profiles["0600 Model Profile Store"]
    API --> History["Transactional History Deletion"]
```

模型只能选择四种动作：激活 Skill、调用 Tool、追问用户或请求完成。SkillRegistry
启动时只扫描仓库的 `skills/<name>/SKILL.md`；列表上下文只暴露名称、描述和允许
工具，激活后才注入正文。Tool 的 `required_skill` 和 Skill 的 `allowed-tools` 在加载与
执行时分别校验。

## State machine

```mermaid
stateDiagram-v2
    [*] --> created
    created --> queued: continue
    interrupted --> queued: continue
    queued --> running
    running --> need_permission
    need_permission --> queued: approve or reject
    running --> need_user_input
    need_user_input --> queued: answer
    running --> interrupted: step boundary or restart
    running --> completed
    running --> failed
    running --> max_turns_reached
    created --> cancelled
    running --> cancelled
```

完成不仅依赖模型 Verifier。确定性门禁要求 Markdown Artifact；原始 EEG 输入还要求
EEGLAB JSON 摘要，统计表输入还要求结构化结果 JSON。连续预处理 Tool 还必须引用同一路径的
成功检查 Observation，并且不能继承 Run 级授权。

## MATLAB boundary

Python 以 `create_subprocess_exec` 启动配置的 MATLAB，只传固定 `-batch` 入口。输入、
输出、EEGLAB、Clean Rawdata 和脚本路径通过环境变量传递，避免把用户文件名拼进 MATLAB
表达式。检查入口只读导入 `.set` 或 `.vhdr` 并输出元数据 JSON；预处理入口仅接受 Python
写入的已校验 JSON 配置，在隔离暂存目录生成 `continuous-qc-v1` 的派生 SET/FDT、溯源与 QC。
预处理前后都会校验源包哈希，且每一次预处理调用都必须单独确认。

## Deferred capabilities

RAG、视觉分析、模型微调和 PDF 导出只通过 `/api/capabilities` 报告为 unavailable。
它们不会注册返回演示数据的假 Tool，后续实现可沿用 ToolSpec、Observation 和 Artifact
契约接入，而无需改变核心 Engine。
