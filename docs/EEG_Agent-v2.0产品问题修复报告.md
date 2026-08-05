# EEG_Agent v2.0 产品问题修复报告

修复日期：2026-07-31

## 结论

本次修复把实际产品主流程从“代码内默认理解 sub03”改成了“Run 明确选择 EEG 范式，后端、Agent、MATLAB、结果和页面共同使用同一份范式配置”。原 sub03 功能没有删除，而是保留为 `sub03-ui` 配置；同时新增了事件编号为 1/2、反应编号为 10/11 的 `p300-oddball` 配置。

Human-in-the-loop 方面，Run 路由现在会进入真正的 Run 工作台。Review、Question 和 Permission 都有可见卡片、必要上下文和操作按钮，提交后调用现有后端恢复机制继续运行。

自动化验证结果：后端全量测试通过并达到 90% 覆盖率门槛；前端 7 个测试文件、12 个测试通过；TypeScript 与 Vite 生产构建通过。

## 1. 原始问题

### 1.1 sub03 实验知识被写进执行代码

| 问题位置 | 原始代码/行为 | 原因 | 用户影响 |
| --- | --- | --- | --- |
| `src/eeg_agent/tools/analysis.py` | 事件 21–25 直接映射为 `correct_ui`、四类错误；响应固定为 201/202 | 实验语义、行为统计和工具实现耦合 | 其他实验的事件会被忽略或错误解释 |
| `src/eeg_agent/tools/analysis.py` | ERP 固定以 `correct_ui` 为参考，固定 P2/N2/N400/P3b_LPC 时间窗、ROI、Pz 差异波和拓扑时间点 | ERP 研究假设被当成全局常量 | 非该实验的 ERP 成分和结果不可信 |
| `src/eeg_agent/tools/staged.py` | Epoch 提案只允许 21–25 | 工具输入模型只接受一种实验编码 | 其他事件编号无法进入 ERP/TFR 阶段 |
| `src/eeg_agent/models/openai_compatible.py` | Planner prompt 直接声明 21–25、201/202 的含义 | 模型被要求按 sub03 语义推理 | 即使用户上传其他实验，模型仍可能沿用旧语义 |
| `src/eeg_agent/models/mock.py` | Mock Planner 返回固定事件映射 | 测试模型复制了同一假设 | Mock 验收不能发现跨范式问题 |
| `matlab/eeg_agent_workbench_from_env.m` | recording probe 固定识别 21–25、201/202，并含固定样本 422628 | MATLAB 边界保留了单被试验证逻辑 | 裁剪建议和记录探测可能对其他数据失效 |
| `src/eeg_agent/tools/analysis.py` | 最终报告包含 Qwen/sub03 草稿名称和固定叙述 | 样例报告进入正式模板 | 报告可能引用错误实验或模型名称 |
| `frontend/src/pages/AnalysisPage.tsx` | 聚合条件只特判 `all_errors`，条件直接显示内部英文键 | 页面知道特定结果结构 | 新范式条件名称显示不友好，基础条件计数可能错误 |
| `frontend/src/pages/AnalysisPage.tsx`、`ReportPage.tsx` | 只匹配固定的 `eeg_dataset_summary.json` | 后端产物已采用哈希文件名，前端仍按旧名寻找 | 页面可能显示“没有结果” |

### 1.2 Human-in-the-loop 后端存在，产品入口断裂

后端已经能够持久化 `ReviewRequest`、用户问题和权限请求，也能够在决策后恢复 Run，但原路由把 `/runs/:runId` 重定向到分析结果页，用户很难进入已有的 `RunWorkspacePage`。

结果是：

- 用户看得到“等待”状态，却看不到完整原因和 Proposal。
- Pending Review 没有稳定的 Approve/Reject 入口。
- Question 和 Permission 即使局部组件已有实现，也没有成为主流程中的明确操作点。
- 上传完成后的页面暗示流程会自动继续，与实际科学审核门禁不一致。

## 2. 根本原因

### 2.1 实验知识没有独立的数据模型

事件、条件、反应、ERP、TFR 和记录裁剪规则分散在 Python、Prompt、Mock、MATLAB 和 React 中。各层都拥有一份“实验真相”，因此任何新实验都需要同步修改多处代码。

### 2.2 Run 没有携带统一的范式上下文

原 Run 不能明确回答“当前分析的是哪个实验”。Planner 和 Tool 只能依赖默认常量或用户自然语言，无法在执行前验证观察到的事件是否属于当前实验。

### 2.3 状态能力和用户界面没有通过路由闭环

后端 Manager 已具备 `decide_review`、`answer_user_input`、`decide_permission` 和自动恢复逻辑，但主路由没有把用户带到能够执行这些操作的页面。

## 3. 修改文件

### 3.1 新增范式配置与注册表

- `config/paradigms/sub03-ui.json`
- `config/paradigms/p300-oddball.json`
- `src/eeg_agent/paradigms.py`
- `src/eeg_agent/config.py`

`ParadigmRegistry` 在启动时加载并严格校验 JSON。未知事件引用、事件属于多个条件、错误参考条件、越界 ERP 时间窗、非法 TFR 频率、未知聚合条件和重复范式 ID 都会直接报错，不会静默回退。

### 3.2 Run、API、Agent 上下文

- `src/eeg_agent/domain/models.py`
- `src/eeg_agent/models/base.py`
- `src/eeg_agent/runtime/engine.py`
- `src/eeg_agent/api/container.py`
- `src/eeg_agent/api/schemas.py`
- `src/eeg_agent/api/app.py`

Run 通过 `constraints.paradigm_id` 保存范式选择。`POST /api/runs` 会验证 ID，`GET /api/paradigms` 提供目录，Run Detail 返回完整范式，`ModelContext` 把相同配置交给 Planner。

### 3.3 EEG Workflow、模型和 MATLAB

- `src/eeg_agent/tools/workbench.py`
- `src/eeg_agent/tools/staged.py`
- `src/eeg_agent/tools/analysis.py`
- `src/eeg_agent/models/openai_compatible.py`
- `src/eeg_agent/models/mock.py`
- `matlab/eeg_agent_workbench_from_env.m`
- `skills/erp-analysis/SKILL.md`

分析配置推荐、Recording、Epoch、Behavior、ERP、TFR、报告和 Agent Prompt 都改为从当前 Run 的范式读取参数。

### 3.4 Human-in-the-loop 前端

- `frontend/src/App.tsx`
- `frontend/src/api.ts`
- `frontend/src/pages/UploadPage.tsx`
- `frontend/src/pages/RunWorkspacePage.tsx`
- `frontend/src/components/RunTracePanel.tsx`
- `frontend/src/pages/AnalysisPage.tsx`
- `frontend/src/pages/ReportPage.tsx`

上传页提供范式选择；创建 Run 时显式发送 `paradigm_id`；上传完成后进入 `/runs/:runId`；工作台和结果页的运行轨迹都能处理 Review、Question 和 Permission。

### 3.5 测试与 Windows 可靠性

- `tests/test_paradigms.py`
- `tests/test_staged_analysis.py`
- `tests/test_storage_tools_permissions.py`
- `tests/test_continuous_preprocessing.py`
- `tests/test_foundation_modules.py`
- `tests/test_model_profiles.py`
- `frontend/src/App.test.tsx`
- `frontend/src/components/RunTracePanel.test.tsx`
- `frontend/src/pages/AnalysisPage.test.tsx`
- `frontend/src/pages/UploadPage.test.ts`
- `frontend/src/test/paradigmFixtures.ts`
- `src/eeg_agent/artifacts.py`
- `src/eeg_agent/tools/matlab.py`
- `src/eeg_agent/cli.py`

二进制 Artifact 发布改为 Windows 二进制模式下边复制边计算大小和 SHA-256，避免文本模式换行转换造成“发布后哈希变化”。Windows 测试/开发用的 POSIX shebang MATLAB shim 会通过 Git for Windows `sh.exe` 运行；真实 `matlab.exe` 仍直接启动。

## 4. 修改逻辑

### 4.1 EEG Paradigm Configuration

每份配置明确包含：

- `events`：事件编码到语义名称的映射。
- `conditions`：条件标签、一个或多个事件编号、reference/target/comparison 角色。
- `responses`：正确、错误和边界事件。
- `recording`：是否根据平衡 block 计算裁剪点、block 边界事件。
- `erp`：Epoch、Baseline、参考条件、成分时间窗、ROI、聚合条件、绘图通道和拓扑时间点。
- `tfr`：条件、通道、总频率范围、Epoch/Baseline 和命名频带。

```mermaid
flowchart LR
    A["上传 EEG 并选择范式"] --> B["RunConstraints.paradigm_id"]
    B --> C["ParadigmRegistry 严格校验"]
    C --> D["ModelContext / Planner"]
    C --> E["Recording / Epoch / Behavior / ERP / TFR Tools"]
    E --> F["范式 ID、名称和配置哈希写入结果"]
    F --> G["React 使用范式标签展示条件和报告"]
```

事件字符串会规范化常见的 `Stimulus/S 21`、`Response/201`、`S 2` 形式，但只做格式规范化，不根据数字猜测语义。

如果观察事件与所选范式没有交集，分析配置会写入 unresolved requirement，Planner 被要求向用户提问或切换配置，不能强行套用。

### 4.2 P300 oddball

新配置提供：

- Standard：事件 1。
- Target：事件 2。
- 正确/错误响应：10/11。
- ERP：-200–800 ms，基线 -200–0 ms。
- P300：300–600 ms，ROI 为 Pz/Cz/CPz。
- TFR：theta、alpha、beta 频带。

这些值不是新的全局常量，只存在于 `p300-oddball.json`。修改事件编号、条件名称、ERP 时间窗或 ROI 只需要复制并编辑配置文件。

### 4.3 保留 sub03

原事件 21–25、响应 201/202、四类错误条件、P2/N2/N400/P3b_LPC、ROI 和 TFR 参数全部保留在 `sub03-ui.json`。旧调用兼容层仍以该配置生成历史常量，但正式 Run 工具每次都会根据 `paradigm_id` 重新取配置。

为避免破坏已有 API/测试客户端，未显式传入范式的旧 Run 仍默认 `sub03-ui`；新版上传页会显式选择并提交范式，默认展示 P300 oddball。新的 API 客户端应始终传 `paradigm_id`。

### 4.4 动态 ERP/TFR 与报告

ERP 分析不再固定 `correct_ui`：

1. 根据 `conditions[*].event_codes` 从 Epoch 中找条件。
2. 根据 `erp.reference_condition` 选择参考。
3. 根据 `erp.aggregates` 动态生成聚合条件。
4. 对每个配置成分使用自己的时间窗和 ROI。
5. 差异波通道、ERP 图通道和拓扑时间点来自配置。
6. 结果包含范式 ID、名称、配置哈希和参考条件。

TFR 把配置频带传入 MATLAB，并返回通用 `band_power_db`。旧 theta/alpha 字段继续保留以兼容已有结果消费者。

最终报告改成通用“模型辅助综合叙述”，移除了 Qwen/sub03 固定草稿和固定 claim ID。报告及 manifest 记录当前范式及配置哈希。

### 4.5 Human-in-the-loop 闭环

```mermaid
stateDiagram-v2
    [*] --> Running
    Running --> NeedPermission: Tool 需要授权
    NeedPermission --> Running: 允许一次 / 本 Run 允许
    NeedPermission --> Running: 拒绝并记录 Observation
    Running --> NeedUserInput: Agent 提问
    NeedUserInput --> Running: 提交答案
    Running --> PendingReview: 产生科学 Proposal
    PendingReview --> Running: Approve / Reject
    Running --> Completed
```

Review Card 显示 Review 类型、当前数据版本、配置哈希/Proposal、候选项和风险说明；Approve 会连同 `proposal_hash`、选中候选和配置覆盖一起提交，Reject 也有明确入口。

Question Card 显示后端原始问题、输入框和提交按钮。提交成功后清空输入并刷新 Run。

Permission Card 显示工具名称、申请原因、风险等级、完整输入和影响范围，支持允许一次、本 Run 允许和拒绝。

`RunWorkspacePage` 订阅 Review、DatasetVersion、Permission 和 UserInput 的 SSE 事件；SSE 失败后会退化为轮询。三个决策 API 都调用现有 Run Manager，后端在持久化决定后自动恢复 Run，不要求用户额外点击隐藏的 Continue。

## 5. 真实用户模拟

### 5.1 非 sub03 的 P300 用户

测试数据使用与 sub03 完全不同的事件 1/2 和响应 10/11：

1. 创建 `p300-oddball` Run。
2. 上传新的 MAT EEG，验证 Fz/Cz/Pz 和 250 Hz 被真实解析。
3. 模拟 inspection 返回 `Stimulus/S 1`、`S 2`、`Response/10`。
4. 推荐工具生成 P300 范式配置、300–600 ms P300 和 Pz/Cz/CPz ROI，且没有事件不匹配警告。
5. Behavior 输出 `standard`、`target`，没有生成 `correct_ui`。
6. ERP 对合成 Epoch 输出 `standard: 6`、`target: 6`，参考条件为 `standard`，成分仅为 `P300`。
7. React 结果页显示“P300 · 目标刺激”和范式定义的中文标签。

结论：非 sub03 事件不会再被当成 21–25 处理，分析参数和展示来自所选配置。

### 5.2 Review

前端测试模拟待审核 Epoch Proposal，用户查看当前 DatasetVersion、风险和候选 `epoch:3`，勾选后点击 Approve。请求被发送到：

`POST /api/runs/{run_id}/reviews/{review_id}`

请求携带 proposal hash 和候选项，成功后刷新 Run。后端端到端测试同时验证审核批准后 Run 进入下一工具权限阶段，说明恢复机制有效。

### 5.3 Question

前端测试模拟 `NEED_USER_INPUT`，用户看到“请选择事件编码”，输入答案并提交到：

`POST /api/runs/{run_id}/input`

后端已有端到端测试验证答案持久化后 Run 自动继续到下一状态。

### 5.4 Permission

前端测试模拟 `apply_epoch_decision` 权限请求，验证用户先看到原因、输入和影响范围，再选择“允许一次”。请求发送到：

`POST /api/permissions/{request_id}`

成功后刷新 Run。

### 5.5 路由

路由测试直接访问 `/runs/run-route-test`，确认渲染 Run 工作台，而不是重定向到分析结果页。

## 6. 测试结果

| 检查 | 结果 |
| --- | --- |
| Backend `pytest` | 116 通过，3 跳过；覆盖率 90.00%，达到门槛 |
| P300 配置推荐新增场景 | 1 通过 |
| Frontend `npm test -- --run` | 7 个测试文件、12 个测试通过 |
| Frontend `npm run build` | TypeScript 与 Vite 生产构建成功，1745 modules transformed |
| Ruff | `All checks passed` |
| MyPy strict | 63 个 source files 无问题 |
| Git whitespace check | 无 whitespace error；仅 Windows LF/CRLF 提示 |

3 个后端跳过项中，两个是当前 Windows 账户没有创建符号链接的权限；另一个需要本机许可 MATLAB/EEGLAB。安全校验本身没有被移除。

## 7. 修复后是否支持通用 EEG 数据分析

### 已支持

- 通过配置切换 sub03 UI 错误实验和 P300 oddball。
- 自定义事件编号、条件名称、正确/错误响应。
- 自定义 ERP Epoch、Baseline、参考条件、成分、ROI、绘图通道和拓扑时间。
- 自定义 TFR 条件、通道、频率范围和命名频带。
- 事件不匹配时拒绝猜测，并把问题交给用户。
- 前端使用当前范式标签展示条件和 ERP 结果。
- Review、Question、Permission 可见、可操作并能恢复运行。

### 尚未实现或仍有限制

- 没有自动从任意 EEG 猜测实验范式；范式语义必须由用户选择或由研究者提供 JSON。这是避免科学误判的有意限制。
- 配置目录在应用启动时加载；当前没有网页范式编辑器和热重载。
- 完整 staged MATLAB 工作流的主要输入仍是 EEGLAB SET/BrainVision VHDR。MAT/CNT/EDF 可以用于现有解析/波形能力，但不能据此声称已经完成相同的 MATLAB 预处理链。
- 本机未配置可运行的许可 MATLAB/EEGLAB，因此本次只验证了 Python/MNE 工具逻辑、MATLAB 调用边界和自动化 shim；真实实验文件仍需要在课程 MATLAB 环境做一次人工验收。
- `src/eeg_agent/tools/erp.py` 是未注册到当前产品 ToolRegistry 的旧独立 ERP 工具，仍保留可覆盖的通用默认参数；正式 Agent Workflow 使用已配置化的 `tools/analysis.py`。后续可合并或标记弃用，避免维护两套 ERP 实现。

## 8. 用户体验评价

修复前，用户需要理解内部 Run 状态，并且上传非 sub03 数据后无法判断系统是在分析真实实验，还是在套用旧模板。

修复后，用户首先选择实验范式；页面会显示当前范式和真实条件标签。若事件不匹配，系统明确停下并请求确认。涉及数据变更、候选剔除或工具权限时，用户能在当前 Run 页面看到“为什么需要操作、会影响什么、模型建议什么”，然后做出可审计的决定。

当前产品已经从“可运行的单实验代码”推进到“具备两个范式、可扩展配置和完整人工门禁的 EEG 分析框架”。距离对任意实验开箱即用仍有两步：补充更多经过研究者确认的范式配置，以及在真实 MATLAB/EEGLAB 环境完成跨数据集验收。
