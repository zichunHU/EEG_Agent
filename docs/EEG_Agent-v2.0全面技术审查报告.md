# EEG_Agent v2.0 全面技术审查报告

审查日期：2026-07-31  
审查对象：`D:\homework project\EEG_Agent-v2.0` 当前工作区实际代码  
审查方式：静态代码审查、架构与数据流分析、用户旅程检查、全量自动化测试与生产构建验证  
审查边界：本次未修改业务源码；当前工作区包含此前产品修复留下的未提交改动，本报告以这些实际改动为审查基线。

## 1. 执行摘要

### 1.1 总体结论

EEG_Agent v2.0 已经不是简单 Demo。它具备一个优秀科研原型应有的主要骨架：

- 受控的 `Planner → Skill → Permission → Tool → Observation → Verifier` Agent 闭环；
- FastAPI、SQLite、Run 工作区和 SSE 组成的可恢复单机服务；
- 配置驱动的事件、条件、ERP 与 TFR 范式；
- 原始上传只读、派生 Artifact、SHA-256、DatasetVersion 和 Review 审核链；
- 真实 EEGLAB/MNE 工具边界，而不是伪造分析结果；
- React 用户界面中的 Review、Question、Permission 操作入口；
- 90% 后端覆盖率门禁及前端组件测试。

但是，当前系统尚不能被定义为“可直接用于正式、多用户、可发表研究的通用 EEG Agent 平台”。更准确的定位是：

> 一个架构较完整、证据意识较强、适合单机受控试用的单被试 EEG 科研原型工作台。

阻止它进入真实科研场景的不是功能数量，而是几个平台级闭环仍不完整：

1. ICA 阶段没有严格绑定父 DatasetVersion 与实际输入 Artifact，版本链可被错误拼接；
2. 后端默认范式仍是 `sub03-ui`，且 TFR 存在固定 `0–800 ms` 汇总窗口，通用化尚未彻底；
3. Review 批准内容与最终执行参数只做了部分字段校验；
4. DatasetVersion、Manifest 尚未冻结完整软件环境、模型、Prompt、Skill 和可移植配置；
5. “本 Run 允许”的真实授权范围是整个工具名，前端却描述为相同输入范围；
6. 外部 LLM 文本传输缺少研究数据脱敏与显式数据出境策略；
7. 多个重型 MATLAB Run 可以并发启动，没有资源队列、内存预算或孤儿进程治理；
8. 真实 MATLAB/EEGLAB 完整链路未在本次测试中执行，当前科研正确性主要由 fake runner 和 Python 合成数据测试证明。

### 1.2 成熟度评分

| 维度 | 评分 | 结论 |
|---|---:|---|
| 架构可扩展性 | 7/10 | 模块边界和协议清晰，但单进程调度、外置资源打包和范式扩展入口仍有限 |
| 代码可维护性 | 7/10 | Pydantic、类型检查和测试较强；大文件、重复前端逻辑及无正式迁移框架拉低评分 |
| Agent 可控性 | 7/10 | 动作受限、权限和最大轮次有效；模型上下文、恢复与授权粒度仍需加强 |
| 数据可追溯性 | 7/10 | SHA-256、Artifact、Review、DatasetVersion 已成体系；尚非不可篡改、完全可复现链 |
| 科研方法严谨性 | 5.5/10 | 单被试探索性 ERP/TFR 可用；不是群体推断，也缺少跨环境验证与方法学验证集 |
| 产品可用性 | 6.5/10 | 主流程能走通，HITL 已补齐；状态文案、原始 JSON 和只读格式旅程仍会困扰普通用户 |
| 安全与隐私 | 5/10 | localhost 单用户边界合理；若扩展到真实科研团队，认证、脱敏、密钥和审计强度不足 |

## 2. 当前系统架构

```mermaid
flowchart LR
    U["科研用户"] --> FE["React + React Router"]
    FE -->|"REST"| API["FastAPI API"]
    FE -->|"SSE / 轮询降级"| API

    API --> RM["RunManager<br/>单进程内存任务表"]
    RM --> RE["RunEngine"]
    RE --> MC["ModelController"]
    MC --> MOCK["Mock Model"]
    MC --> OAI["OpenAI-compatible / DeepSeek / 本地模型"]

    RE --> SR["SkillRegistry<br/>项目内 SKILL.md"]
    RE --> PM["PermissionManager"]
    RE --> TE["ToolExecutor"]
    RE --> AC["确定性 Acceptance Gate"]

    TE --> BI["内置文件/报告/结果工具"]
    TE --> EEG["EEG Workbench Tools"]
    EEG --> PY["MNE / NumPy / SciPy"]
    EEG --> MAT["固定 MATLAB 入口<br/>EEGLAB / Clean Rawdata / ICLabel"]

    API --> DB["SQLite Repository<br/>Run / Step / Event / Review / Version"]
    TE --> WS["Run Workspace<br/>uploads / staging / artifacts"]
    DB --> WS
    API --> PS["本地 Model Profile JSON"]
```

### 2.1 Backend 评价

设计优点：

- `src/eeg_agent/api/container.py` 是明确的 composition root，依赖组装集中；
- `src/eeg_agent/domain/models.py` 统一了 Run、Step、Permission、Review、Artifact 和 DatasetVersion 数据契约；
- `src/eeg_agent/runtime/engine.py` 不允许模型直接执行任意代码，只接受四类结构化动作；
- `src/eeg_agent/tools/executor.py` 统一执行输入校验、Skill 前置条件、超时、结果大小限制和事件记录；
- MATLAB 只通过项目固定入口和环境变量调用，未把用户文件名拼接进 MATLAB 表达式；
- `ArtifactPublisher` 采用排他创建、复制时哈希、复制后复核和批量数据库注册；
- 服务明确限制为 localhost 和单 worker，当前威胁模型没有假装支持多用户。

设计缺陷与风险：

- Repository 每次操作创建独立 SQLite 连接，`_run_detail` 又串行查询十类对象；SSE 触发刷新时会形成查询放大；
- RunManager 的任务状态只存在于进程内，服务重启后只能把运行中任务标为 `interrupted`，不能恢复到工具内检查点；
- SQLite 初始化使用 `CREATE TABLE IF NOT EXISTS` 后直接把版本更新为 3，没有真正的逐版本 migration；
- Python package 只打包 `src/eeg_agent`，而 `config/`、`skills/`、`matlab/` 和 `frontend/dist` 位于包外；当前部署实际上依赖源码目录结构；
- `api/app.py` 的 MATLAB 状态接口返回本机绝对路径；在 localhost 场景影响有限，多用户化前必须删除或脱敏；
- Artifact 下载只检查记录归属和文件存在，不在下载前复核登记的 SHA-256。

### 2.2 Frontend 评价

设计优点：

- `frontend/src/App.tsx` 已正确映射 `/runs/:runId` 到 Run Workspace；
- 上传、Run 工作台、分析、报告、历史和设置的产品页面已形成完整信息架构；
- `frontend/src/api.ts` 集中定义 API 类型、超时和错误处理；
- Run Workspace 支持 SSE，失败后退化到 3 秒轮询；
- Review、Question、Permission 都能在真实后端状态上进行操作；
- 页面明确避免用占位图或模拟数值冒充 ERP 结果。

设计缺陷与风险：

- 状态管理主要依靠页面本地 state、URL 和 localStorage，没有统一的服务端状态缓存层；
- `RunWorkspacePage.tsx` 与 `RunTracePanel.tsx` 各自实现一套 Review、Question、Permission 逻辑，已经出现文案和行为漂移；
- `AnalysisPage.tsx:149-151` 在 `need_permission` 时提示“无需进行页面操作”，但同页底部的 `RunTracePanel` 正在等待用户授权；
- Review 仍大量展示原始 JSON，高级参数覆盖甚至要求用户手写 JSON，不适合普通科研用户；
- CNT、EDF、MAT 只支持浏览。上传后 Run 保持 `created` 且不能继续，用户需要自行点击“查看真实波形”，容易误以为任务卡死；
- Report Page 在浏览器内重建中文检查报告时，预览内容不一定与下载的原始 Markdown 字节一致；审计界面应明确区分“原始 Artifact”和“界面派生视图”。

## 3. Agent 系统审查

### 3.1 Planner

`runtime/engine.py` 每轮构造 ModelContext，调用 ModelController 的 `plan`，再持久化 PlannerDecision。OpenAI-compatible adapter 使用严格 JSON schema，并在系统 Prompt 中规定阶段顺序、范式约束、Review 硬门禁和禁止编造规则。

优点：

- Planner 动作空间有限，不能绕开 Registry 调用任意函数；
- Pydantic 拒绝动作字段不完整的模型输出；
- Prompt 明确把上传和 Tool 输出视为不可信数据；
- 同一工具和输入连续失败三次会终止，最大轮次最多 100，基本阻止无限循环。

风险：

- 控制能力仍主要依赖 Prompt；真正的阶段状态机没有独立于 LLM 编排成确定性 workflow；
- 每轮把全部 steps、files、reviews、versions 和 user requests 重新发送给模型，长 Run 会产生 token 膨胀；
- 当前选中的图片会同步读两次，一次做哈希、一次做 Base64，且文件读取发生在事件循环代码中；
- Planner 和 Tool 日志会记录完整 `tool_input`，可能包含实验说明、文件名或敏感研究信息；
- Run 没有冻结模型 Profile。Run 在 Review/Question 暂停期间可以切换全局模型，恢复后由另一模型继续规划。

建议：

- 把 EEG 主流程改为显式状态机/DAG，LLM 只负责选择已开放的边或提出参数；
- 为 ModelContext 增加滚动摘要和结构化“当前状态快照”，不要无限发送历史；
- 每个 Run 创建时冻结 `model_profile_revision`、Prompt 版本和 Skill hash；
- 将 Planner 日志改为字段白名单或哈希，敏感输入只进入受保护审计存储。

### 3.2 Tool Executor

优点：

- 输入和输出均有模型校验；
- Skill、前置 Tool、权限、超时和输出大小统一检查；
- MATLAB 子进程有自己的超时与 kill；
- Tool 事件与 Step Observation 可追踪。

风险：

- Executor 对前置 Tool 只检查“同名工具曾成功”，没有统一校验相同路径、Artifact 或 DatasetVersion；
- 超时取消不能保证所有线程任务或外部子进程都立即停止；服务进程被强杀时可能留下 MATLAB 进程；
- 未分类的异常会冒泡到 Engine 并令整个 Run 失败，缺少“可重试、参数错误、环境错误、数据错误”的结构化错误分类；
- 没有 CPU、内存、MATLAB License 和并发配额。

建议：

- 前置条件改为声明式 Evidence Contract，例如 `requires_artifact(stage=continuous, role=ica_branch)`；
- 引入 ToolError taxonomy 和 retry policy；
- Windows 使用 Job Object、POSIX 使用 process group，确保取消和崩溃时清理整个 MATLAB 进程树；
- 增加全局与每 Run 资源信号量。

### 3.3 Verifier 与完成门禁

系统采用“模型 Verifier + 确定性 Acceptance”双重判断，这是正确方向。Markdown、证据绑定和 PDF 请求会被确定性门禁检查。

不足：

- Acceptance 更关注“文件是否存在”，不验证最终 Artifact 的哈希、范式匹配、版本链连续性或所有 Review 已完成；
- Review 使用 `NEED_USER_INPUT` 状态，与普通问题共用状态，监控与产品文案无法准确区分；
- Run 完成前没有独立的 scientific validation summary，例如事件覆盖率、剩余 epoch、缺失 ROI、TFR 空结果。

建议：

- 新增 `PENDING_REVIEW` 或 `WAITING_REVIEW`；
- 完成门禁验证：无 pending Review、Manifest 可复核、最终版本可达、所用 Artifact 均属于最终版本链；
- 输出机器可读 `validation_summary.json`。

### 3.4 Permission 与 Review

已实现的安全基础：

- Permission 请求绑定 `tool_name`、完整输入和 `input_hash`；
- `always_confirm` 工具不能继承 Run grant；
- Review 绑定 proposal hash、Run、kind 和 parent DatasetVersion；
- Review 候选只能从服务端记录的 candidate ids 中选择。

重要缺口：

1. `storage/repository.py:200-205,648-651,688-693` 的 Run grant 只以 `(run_id, tool_name)` 为键。前端却说明会复用“同一工具与输入范围”的授权。对非 `always_confirm` 工具，批准一次后不同参数仍可能被自动允许。
2. `tools/staged.py:587-608` 只校验部分连续预处理参数。`reference_channels`、`auxiliary_channels`、`asr_burst_criterion` 等未与 Review Proposal 逐项绑定。
3. `line_noise_hz` 会被推荐和展示，但 `ContinuousApplyInput` 与 MATLAB continuous action 没有对应执行字段；这是“建议存在、执行缺失”的断链。
4. `ApplyEpochDecisionTool` 可从 Tool 输入覆盖 `tfr_window_seconds`，但该字段并非 Epoch Review 中批准的参数。

建议：

- Run grant 改为 `(run_id, tool_name, policy_hash)`，policy hash 至少覆盖规范化输入和允许变化的字段；
- Review 存储并验证最终 canonical execution config，而不是维护手写字段映射；
- UI 同时展示“科学审核”和“系统权限”的不同目的，避免用户把权限批准误认为方法学批准。

## 4. EEG 分析流程审查

### 4.1 当前真实流程

```mermaid
flowchart TD
    A["上传 SET/FDT 或 VHDR/VMRK/EEG"] --> B["inspect_eeg_bundle<br/>只读检查与源哈希"]
    B --> C{"Recording Review"}
    C --> D["recording_apply<br/>裁剪/合并"]
    D --> E["再次 inspect 派生记录"]
    E --> F["recommend_analysis_config<br/>范式 + 数据证据"]
    F --> CR{"Continuous Review"}
    CR --> CA["continuous_apply<br/>FIR / 参考 / 插值 / 可选 ASR"]
    CA --> G["fit_ica<br/>扩展 Infomax + ICLabel"]
    G --> H{"ICA Review"}
    H --> I["apply_ica_decision"]
    I --> J["epoch_propose<br/>幅度/联合概率/异常通道比例"]
    J --> K{"Epoch Review"}
    K --> L["apply_epoch_decision<br/>ERP 与 TFR epoch"]
    L --> M["Behavior / ERP / TFR"]
    M --> N["报告 + bindings + manifest"]
```

CNT、EDF、MAT 目前只能进入 MNE/SciPy/NumPy 的只读波形浏览，不进入完整可变处理链。

### 4.2 与 EEGLAB/MNE 规范的一致性

做得较好的部分：

- 连续数据使用 `pop_eegfiltnew`，没有自定义不可审计滤波器；
- 重参考使用 `pop_reref`，坏道使用 `eeg_interp(..., 'spherical')`；
- ASR 默认关闭，只有批准后才执行；
- ICA 使用固定随机种子、估计秩、extended Infomax，并把权重迁移回分析带宽数据；
- ICLabel 只产生候选，不自动删除；
- Epoch 使用 `pop_epoch`、`pop_rmbase`，坏 epoch 由用户选择后 `pop_rejepoch`；
- TFR 使用 `newtimef`，ERP 使用 MNE Epochs 和 Evoked；
- ERP 统计明确标记为 `within-subject exploratory; not population inference`。

需要科研负责人确认的部分：

- 当前 ERP 效应量和置换检验基于单被试 trial 作为样本；它可以作为探索性被试内结果，不能替代被试层面的群体统计；
- 置换的可交换性、试次顺序、条件不平衡和时间漂移没有建模；
- 没有预注册对比、最小试次数、信噪比或数据质量阈值门禁；
- 没有自动生成方法学报告中的滤波阶数、过渡带、EEGLAB 插件版本与全部环境信息；
- 没有群体层面多重比较、cluster permutation、mixed effects 或功效分析。

### 4.3 范式通用性

已经实现：

- `config/paradigms/*.json` 配置事件、条件、响应、ERP epoch/baseline、成分窗口、ROI、TFR 条件/通道/频段；
- Pydantic 验证未知事件、事件重复、窗口顺序、参考条件和聚合引用；
- P300 与原 sub03 范式并存；
- 事件标签可规范化 `Stimulus/S 21`、`Response/201`、`S 2`；
- ERP 结果包含范式 ID 和配置 hash。

仍未完全通用：

1. `domain/models.py:167-170` 的 API 默认范式仍是 `sub03-ui`。只有当前 React 上传页显式覆盖为 `p300-oddball`；其他 API 客户端遗漏该字段时仍会回到 sub03。
2. `matlab/eeg_agent_workbench_from_env.m:384` 将 TFR band power 汇总窗口固定为 `0–800 ms`，没有从 paradigm configuration 读取。
3. `newtimef` cycles 固定为 `[3 0.5]`，TFR 时间分辨率方案不可配置。
4. ERP ROI 使用大小写敏感的精确通道匹配，`Pz` 与常见的 `PZ` 会被视为不同通道；全部 ROI 缺失时该成分被静默跳过。
5. `AnalyzeTfrTool` 接受调用方覆盖 channels、event_types、frequency 和 baseline，却未像 Epoch Tool 一样校验 event 是否属于当前范式。
6. Behavior Tool 仍允许调用方覆盖事件和正确/错误反应，这会旁路配置文件。
7. 范式配置只能由开发者放入服务器目录；科研用户不能在 UI 中创建、导入、校验和版本化自己的范式。
8. `events` 与 `conditions[*].event_codes` 重复表达映射，但未验证事件语义与 condition id 一致，配置可能内部语义冲突。

结论：

> 当前是“配置可切换”，还不是“科研用户可自助定义并验证任意实验范式”。

### 4.4 建议的通用 EEG Pipeline

将现有 `ParadigmConfig` 拆成三个可版本化对象：

1. `ParadigmDefinition`：事件、条件、响应、实验结构；
2. `AnalysisProtocol`：预处理、ICA、epoch、ERP/TFR、统计与 QC 门槛；
3. `ExecutionSnapshot`：本次 Run 实际批准并执行的完整参数、输入 hash、软件环境和模型版本。

Pipeline Stage 应实现统一接口：

```text
inspect → validate_paradigm → preprocess → ica_fit → ica_apply
→ epoch → subject_level_features → report
```

每个 Stage 声明：

- 接受的输入 stage 与 Artifact role；
- 参数 schema 与协议版本；
- 是否需要科学 Review、系统 Permission；
- 输出 Artifact role、质量指标和失败分类；
- 可重复性信息与资源估计。

## 5. 数据管理、追溯与可复现性

### 5.1 已实现的能力

- 上传和 Artifact 均计算 SHA-256；
- SET/FDT、BrainVision companion 在处理前解析并在处理后验证未变化；
- Artifact 使用排他创建，默认不覆盖；
- DatasetVersion 保存 stage、parent、profile、config hash、source hashes 和输出 Artifact 引用；
- Review 决定、Permission、Model invocation 和 Tool 生命周期进入事件表；
- 最终 Bundle 包含 report、bindings、review decisions、dataset versions 与 manifest；
- 删除历史时先把工作区移入 trash，再执行数据库事务，并支持崩溃恢复。

### 5.2 关键问题

#### P1：DatasetVersion 父链可以错误绑定

`tools/staged.py:249-280` 的 `FitIcaTool` 只把两个路径解析到当前 Run 工作区，没有调用 `_require_version_artifact` 验证：

- parent version 属于当前 Run；
- parent stage 是 `continuous`；
- `analysis_path` 与 `ica_path` 正是 parent version 的两个 Artifact。

`_run_and_publish` 随后只按 ID 读取父版本并复制其 `source_hashes`。数据库外键也只约束 parent ID 存在，不约束父子属于同一 Run。因此错误或恶意输入可创建一条表面有效、实际来源错误的版本链。

#### P1：config hash 不可移植

执行前，多个 Tool 会把相对路径改成当前机器的绝对路径；随后 `_run_and_publish` 对包含绝对路径的 config 计算 SHA-256。同一数据和相同科学参数在另一台机器或另一个 Run 上会得到不同 hash。发布的 config Artifact 也会泄露本机目录结构。

#### P1：可复现信息不完整

当前 Manifest 没有完整冻结：

- Git commit 与脏工作区 diff；
- Python、MNE、NumPy、SciPy 版本；
- MATLAB、EEGLAB、Clean Rawdata、ICLabel、DIPFIT、FIRfilt 版本；
- OS、CPU/GPU、随机算法版本；
- Model Profile revision、Prompt hash、Skill hash、请求 ID、token 使用；
- 输入 Artifact 与每一级 parent Artifact 的显式 Merkle/DAG 关系。

#### P2：Artifact 不是防篡改存储

SHA-256 在发布时登记，但文件仍可由本地进程修改；下载和后续普通读取不总是复核 hash。Event 表也不是 hash chain，因此“可审计”目前表示应用层留痕，不表示不可抵赖。

#### P2：上传事务与并发

- 多文件数据包逐个保存；第二或第三个 companion 失败时，前面的文件仍保留；
- 总配额先查询再写入，并发上传可能同时通过检查；
- Run 在等待 Permission/Review 时仍允许继续上传，新文件会改变后续模型上下文。

### 5.3 可复现性目标

建议每个最终 Bundle 生成 `provenance.json`：

```text
source hashes
→ version DAG
→ canonical relative execution config
→ software/container digest
→ paradigm + protocol version
→ review decisions
→ model/prompt/skill revisions
→ result artifact hashes
```

Manifest 下载前自动校验；UI 显示“已验证 / 已损坏 / 环境不完整”，而不是只显示文件数量。

## 6. 普通用户产品旅程审查

### 6.1 当前旅程

1. 用户上传数据并选择范式；
2. SET/VHDR 自动启动 Run，进入 Run Workspace；
3. 用户观看实时步骤和阶段条；
4. Permission、Question 或 Review 卡片出现；
5. 用户批准或补充信息，后端自动恢复；
6. Analysis Page 展示真实波形、ERP 与 Artifact；
7. Report Page 预览并下载 Markdown/JSON。

Human-in-the-loop 的基本闭环已经成立。

### 6.2 用户仍可能迷失的地方

- “Permission”“Review”“DatasetVersion”“Proposal hash”缺少面向科研用户的解释；
- `need_permission` 页面同时告诉用户“无需操作”和“请授权”；
- Review 的风险说明存在，但没有“参数变更前后对比”和推荐值的科研含义摘要；
- Reject 后没有清晰说明 Agent 接下来会重拟方案、询问用户还是失败；
- 长时间 ICA/TFR 任务没有排队位置、预计时间、最近心跳或 MATLAB 阶段；
- Run 中断后只有“继续执行”，没有显示从哪个安全检查点恢复；
- 报告没有“一键下载完整研究包”和 Manifest 校验结果；
- CNT/EDF/MAT 的“只读浏览”和 SET/VHDR 的“完整处理”在上传前不够突出；
- 历史页永久删除符合当前实现，但科研审计更需要归档、只读锁定和保留策略。

### 6.3 三类角色评价

开发者视角：

- 优点：类型、模块、测试和事件模型让继续开发有可靠基础；
- 痛点：跨 Python/MATLAB/React 的协议散落在多处，缺少生成式 API 类型、迁移框架和统一 Stage contract；
- 最优先学习：RunEngine、staged tools、DatasetVersion、Review/Permission 两套门禁及 ArtifactPublisher。

科研用户视角：

- 优点：原始数据不覆盖、重要剔除需要确认、结果声明限制，是可信度的重要基础；
- 痛点：参数含义和证据不够可读，方法学配置不完整，单被试探索性统计容易被误解为正式推断；
- 需要：协议模板、质量报告、批量被试、BIDS、群体统计和可复现实验包。

最终产品用户视角：

- 优点：上传、等待、审批、查看结果的主路径已存在；
- 痛点：过多技术术语、状态矛盾、长任务反馈不足、只读格式旅程和失败恢复不够直观；
- 需要：向导式流程、明确下一步、通知、进度、可撤销/归档和完整包下载。

## 7. 测试体系审查

### 7.1 本次验证结果

| 检查 | 结果 |
|---|---|
| Backend `pytest` | 117 passed，3 skipped |
| Backend branch coverage | 90.03%，达到 90% 门禁 |
| Frontend `npm test` | 7 个测试文件、12 个测试通过 |
| Frontend `npm run build` | 通过；主 JS 约 451 KB，gzip 约 138 KB |
| Ruff | 通过 |
| mypy strict | 63 个 source files，无问题 |

3 个跳过项中：

- 1 个是真实 MATLAB/EEGLAB/Clean Rawdata 集成测试，未设置显式运行开关；
- 2 个是 Windows 环境缺少符号链接权限的安全测试。

### 7.2 测试覆盖的真实含义

现有测试很好地覆盖了：

- API 状态流、权限、Review、用户输入和 SSE；
- 文件路径、配额、Artifact 原子发布和哈希；
- 范式配置验证与非 sub03 P300 合成测试；
- Python ERP 数值与前端 ERP 展示；
- fake MATLAB runner 下的完整版本链；
- 模型 Profile 和视觉授权。

尚未证明：

- 真实 EEGLAB 下 recording → continuous → ICA → epoch → ERP/TFR 全链路；
- 两个不同范式在真实 MATLAB 数据上的结果一致性；
- MATLAB/插件版本升级后的数值回归；
- 浏览器级上传、断网、SSE 降级、Review、恢复和下载 E2E；
- 大文件和多 Run 并发下的内存、吞吐与取消；
- 进程崩溃、磁盘写满、数据库锁、Artifact 被篡改后的恢复；
- DatasetVersion 跨 Run、ICA 路径错绑和 config hash 可移植性；
- 外部 LLM 的数据最小化、Prompt 注入和敏感字段脱敏。

### 7.3 建议新增测试

单元测试：

- FitIca 拒绝跨 Run parent、错误 stage 和非 parent Artifact；
- canonical config hash 在不同根目录保持一致；
- TFR 汇总窗口完全来自协议配置；
- ROI 通道大小写/别名解析和全缺失时硬失败；
- Permission RUN scope 只覆盖明确 policy hash；
- Review 批准值与最终执行 config 全字段一致；
- schema migration 从每个历史版本升级。

集成测试：

- 两个不同事件编号的 P300 配置跑完整 fake runner DAG；
- 真实 MATLAB 合成数据执行完整 staged pipeline；
- 在每个暂停点重启服务后继续；
- Artifact 被修改后，下载、恢复和报告组装均拒绝；
- 多文件上传的事务回滚与并发总配额；
- 模型在 malformed JSON、429、timeout 和切换 Profile 下的确定行为。

E2E 测试：

- 使用 Playwright 运行“上传 BrainVision 三件套 → Review → Approve → Question → Report → Bundle 下载”；
- Reject 后重新拟定方案；
- 页面刷新和深链接 `/runs/:runId` 恢复；
- SSE 断线退化到轮询；
- 键盘、屏幕阅读器和焦点管理；
- CNT/EDF/MAT 只读旅程不会表现为卡住的 Run。

## 8. 性能与工程风险

### 8.1 当前优势

- 上传按 1 MiB 流式写入并同步计算 hash；
- 原始波形 API 限制时间窗和返回值数量；
- MNE 常规格式使用 `preload=False`；
- SET/FDT 外置数据可用 memmap 浏览；
- MATLAB 任务有超时，Artifact 批量发布避免半注册。

### 8.2 主要瓶颈

- MAT 解析可能把大矩阵完整加载并复制到内存；
- ERP 读取完整 Epochs，并为多个条件、ROI 和绘图反复 copy；
- MATLAB 本身会把数据加载到内存，多 Run 可同时启动；
- subprocess `communicate()` 把全部 stdout/stderr 保存在内存；
- ModelContext 每轮发送全部历史，成本随 Run 线性增长；
- 每个 SSE 客户端每 250 ms 轮询 SQLite；
- 前端每个事件重新请求完整 RunDetail，而 RunDetail 包含完整 Step 和 Observation 历史；
- 没有分页、增量 Step API、队列、优先级或 backpressure。

### 8.3 优化顺序

1. 先加全局 MATLAB 并发限制、任务资源估计和取消进程树；
2. RunDetail 拆成 summary、pending-actions、paged-steps、artifacts 四类 API；
3. SSE 改为进程内发布/订阅或数据库通知，而非每客户端 250 ms 查询；
4. 模型只接收状态摘要和最近 N 步，旧证据使用引用；
5. 对 MAT 和大 Epoch 增加磁盘缓存、分块或明确大小门禁；
6. 数据库操作批量化；达到多用户需求时迁移到 Postgres + 对象存储 + Worker Queue。

## 9. 问题优先级

### P0

当前 localhost、单用户假设下未发现必须立即停用系统的数据删除或远程接管级问题。

### P1：进入真实科研试运行前必须完成

| ID | 问题 | 影响 | 建议验收标准 |
|---|---|---|---|
| P1-01 | ICA parent/path 未严格绑定 | 版本链与来源可错误 | 错误 Run、stage、路径全部被 Tool 和 DB 拒绝 |
| P1-02 | 通用化旁路与硬编码 | 非 sub03/P300 范式可能得到错误 TFR/条件结果 | 后端无 sub03 默认；TFR 全参数配置化；事件覆盖不可旁路 |
| P1-03 | Review 只校验部分执行参数 | 用户批准方案与实际执行可不一致 | 执行 config hash 必须等于批准后的 canonical config hash |
| P1-04 | 复现快照不完整 | 同一 Run 无法在另一机器严格复跑 | Manifest 包含代码、环境、协议、模型、Prompt、Skill 与完整 DAG |
| P1-05 | Permission scope 与 UI 不一致 | 用户可能授权超出预期 | 授权范围由 policy hash 表示，前后端文字和行为一致 |
| P1-06 | 外部模型数据治理缺失 | 文件名、实验说明和元数据可能离开本机 | 发送前预览、脱敏、Provider 数据策略和 Run 级同意 |
| P1-07 | 重型任务无资源治理 | 多 Run 可耗尽内存或 MATLAB License | 有队列、并发上限、取消进程树、资源状态 |
| P1-08 | 真实 MATLAB 科研回归未执行 | 测试通过不等于处理结果正确 | 至少两套范式的真实合成/公开数据金标准回归通过 |

### P2：v2.x 应完成

- 正式数据库 migration 与备份/恢复；
- 抽取统一 HITL 组件，修复状态文案冲突；
- 原子多文件上传与并发配额锁；
- Artifact 下载与后续消费时复核 hash；
- 模型 Profile 固定到 Run，禁止暂停期间无记录切换；
- RunDetail 分页、SSE 降载与 ModelContext 压缩；
- 可安装包/容器包含 config、skills、MATLAB scripts 和 frontend；
- 范式 UI 编辑、校验、导入、导出和版本管理；
- README 中“五个 Skill”与实际六个 Skill 等文档漂移修正。

### P3：平台能力

- BIDS 导入导出、DataLad/DVC 集成；
- 多被试与群体统计；
- 认证、团队、项目和角色权限；
- Postgres、对象存储和分布式 Worker；
- PDF/HTML 正式报告、电子签名和归档；
- 经批准的文献/实验知识库 RAG；
- 插件化特征提取、解码、连接性和源定位。

## 10. 版本升级路线图

### v2.1：科研试运行硬化

目标：不扩张功能面，先让现有单被试流程可信、清楚、可恢复。

- 修复 P1-01 至 P1-05；
- 后端强制显式选择范式，不再默认 sub03；
- TFR 测量窗口、cycles、条件标签配置化；
- 统一 HITL 组件与状态；
- 增加 MATLAB 单任务队列、心跳、取消与失败分类；
- 加入完整 E2E 主旅程；
- 生成并验证基础 provenance manifest；
- 完成两套真实或金标准数据回归。

发布门禁：

- 所有 P1 数据完整性测试通过；
- 真实 MATLAB 链路不再默认 skipped；
- P300 与另一非 sub03 范式端到端通过；
- 用户不需要阅读原始 JSON 即可完成默认流程。

### v2.2：通用 EEG 协议平台

目标：把“可切换配置”升级为“可版本化科研协议”。

- `ParadigmDefinition + AnalysisProtocol + ExecutionSnapshot`；
- 范式/协议 UI 编辑、导入导出和 schema version；
- BIDS 单被试导入、事件表与 sidecar 支持；
- Stage Plugin API 与 Artifact role contract；
- 可移植 canonical config；
- 容器化环境和软件版本锁定；
- QC 门禁、试次数/通道覆盖/坐标/事件覆盖质量报告；
- 可复核 HTML/PDF 研究包。

### v3.0：多被试科研平台

目标：从单机 Agent 工作台升级为团队级研究基础设施。

- Subject/Session/Task/Group 数据模型；
- BIDS dataset、批处理、队列和可恢复 Worker；
- 群体 ERP/TFR、mixed effects、cluster permutation；
- 用户认证、RBAC、项目隔离、审计保留和数据加密；
- Postgres + 对象存储；
- 数据去标识、外部模型网关和机构合规策略；
- 文献、实验方案与历史结果 RAG；
- 版本化科研助理工作流、审批签名和可发表方法学导出。

## 11. 建议的下一步修改顺序

第一批只做正确性，不做大重构：

1. 修复 FitIca 的 parent/stage/path 校验，并在 Repository 添加同 Run 父子约束测试；
2. 移除 `sub03-ui` 默认值，要求创建 Run 时显式选择范式；
3. 把 TFR 的 `0–800 ms`、cycles 和所有允许覆盖项纳入协议 schema；
4. 将 Review 批准后的完整 config canonicalize，执行时只接受同一 hash；
5. 修正 Run grant 语义和前端权限文案；
6. 增加这些风险对应的单元与集成测试。

第二批再做可复现性与产品体验：

1. Run 模型/Prompt/Skill/环境快照；
2. Manifest 校验、完整包下载；
3. 统一 HITL 组件和状态机；
4. MATLAB 队列、进度和取消；
5. 浏览器 E2E。

第三批才进入 BIDS、多被试、RAG 和多用户基础设施。

## 12. 最终评价

从开发者角度，v2.0 已经拥有值得继续演进的清晰骨架，不需要推倒重来。  
从科研用户角度，它适合作为受控的单被试探索性分析工具，但输出仍需 EEG 专家复核，不能把单被试 trial 统计直接解释为群体结论。  
从最终产品用户角度，核心旅程已经存在，但仍需要减少术语、统一状态、提供进度与完整研究包。

最终判断：

> EEG_Agent v2.0 已达到“内部科研原型 / 受控试运行候选”水平；完成 P1 项和真实 MATLAB 金标准验证后，可进入小规模科研试用。要达到稳定、可扩展、可维护并可用于正式科研协作的平台级产品，还需要 v2.1 的正确性硬化、v2.2 的协议与可复现体系，以及 v3.0 的多被试与多用户基础设施。
