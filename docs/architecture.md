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
    Engine --> Reviews["Four Scientific Review Gates"]
    Engine --> Visual["Run-local Visual Evidence (max 4)"]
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
EEGLAB JSON 摘要，统计表输入还要求结构化结果 JSON。recording、continuous、ICA、epoch
四阶段分别生成带 proposal hash 和父 `DatasetVersion` 的 ReviewRequest。存在待审阅请求时，
Engine 必须立即暂停；应用工具拒绝未批准、过期、错误父版本或跨 Run 的决定。

## MATLAB boundary

Python 以 `create_subprocess_exec` 启动配置的 MATLAB，只传固定 `-batch` action 入口。输入、
输出、EEGLAB、插件和脚本路径通过环境变量传递，避免把用户文件名拼进 MATLAB 表达式。
入口只接受 Python 写入的已校验 JSON，在隔离 staging 目录执行录制裁剪/合并、连续预处理、
秩感知扩展 Infomax/ICLabel、epoch 和 `newtimef`。Clean Rawdata 按入口函数与关键参数运行时
feature probe，不按版本字符串设置错误下限。源包哈希保持不变，派生 SET/FDT 使用同 stem 并
按版本不可覆盖；整批 Artifact 原子发布，失败回滚。

## Vision and reporting

Profile 必须声明并通过真实 `text/image` 连接测试。Planner 每轮最多接收当前 Run 已选择的
四张 QC 图；首次发送、切换 Profile 或扩大来源类型都要重新授权。报告结论绑定结构化字段或
当前 Run 的 `VisualEvidenceRef`，最终数据包包含 Markdown、SET/FDT、JSON/CSV、PNG、
`report_bindings.json` 与 SHA-256 manifest。RAG、模型微调和 PDF 仍明确 unavailable。
