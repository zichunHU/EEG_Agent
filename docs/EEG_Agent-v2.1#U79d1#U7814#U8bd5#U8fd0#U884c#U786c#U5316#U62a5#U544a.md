# EEG_Agent v2.1 科研试运行硬化报告

## 0. 结论

本轮没有改变 Agent Harness 的 Planner → Tool Executor → Verifier 主架构，而是在科研执行边界增加了四类强约束：数据版本来源校验、科学参数哈希审核、工具输入哈希授权、最终结果可复现快照。

当前系统可继续定位为“单机、可审计、单被试 EEG 科研原型工作台”。它已经具备进入受控科研试运行的工程基础，但尚不能宣称完成真实 MATLAB/EEGLAB 科学有效性验证，也尚不应直接用于临床决策。

## 1. 修改的问题

### 1.1 ICA DatasetVersion 父链完整性

原风险：`FitIca` 只要收到可访问路径，就可能使用不属于当前 Run、stage 不正确或已被替换的文件。DatasetVersion 的父子 ID 表面连续，并不能证明实际输入来自该父版本。

修复：

- Repository 创建子 DatasetVersion 时，校验 parent 存在且与子版本属于同一 Run。
- `FitIca` 执行前要求 parent stage 精确为 `continuous`。
- `analysis_path` 和 `ica_path` 必须同时满足：由 parent version 引用、在 Artifact 表登记、文件后缀符合预期、磁盘文件 SHA-256 与 Artifact 记录一致。
- `_run_and_publish` 再次检查父版本 Run 归属，避免其他 staged tool 绕过父链边界。
- 任一条件不满足时，在 MATLAB 执行前拒绝调用。

用户效果：错误数据来源不再被包装为看似正常的新版本；系统会在分析开始前给出明确失败，而不是生成来源不可信的 ICA 结果。

### 1.2 移除隐式 sub03 范式

原风险：`RunConstraints.paradigm_id` 默认指向 `sub03-ui`，用户没有选择实验时，也可能悄悄按 sub03 事件和条件运行。

修复：

- 默认值改为不可执行的 `unconfigured`，不再默认选择 sub03。
- API 创建 Run 时必须显式提供有效 `paradigm_id`；缺失时返回 HTTP 422 和“需要选择实验范式”。
- 前端创建/上传流程先加载范式列表，要求用户选择后才允许创建 Run，并展示范式描述。
- 当前至少支持 `sub03-ui` 与 `p300-oddball`；未知 ID 同样被 API 拒绝。

设计边界：内部 Repository 仍允许创建未配置的通用 Harness Run，以保留非 EEG Agent 测试和底层引擎用途；面向用户的 EEG Run 创建 API 已强制选择范式。

### 1.3 ERP/TFR 科研参数完全配置驱动

原风险：TFR 的 `0–800 ms`、cycles 等参数存在代码内默认值；ERP 工具输入还可能旁路范式配置。这样会导致审核页面、MATLAB 执行和 Python 汇总使用不同参数。

修复：

- `ParadigmConfig` 成为 ERP/TFR 科研参数的唯一基础来源。
- ERP 配置包括：epoch window、baseline、ROI、条件、bootstrap 次数、permutation 次数和随机种子。
- TFR 配置包括：分析时间窗、汇总时间窗、频率范围、频带、cycles、baseline、通道和条件。
- Schema 校验 baseline/TFR 时间窗是否落在 epoch 范围内、条件是否存在、参考条件是否启用、cycles 是否为正数、频带是否位于总频率范围内。
- MATLAB `newtimef` 的 cycles 和频带汇总时间窗由环境生成的 execution config 提供，不再使用脚本常量。
- ERP/TFR 工具不再接收可直接旁路配置的科研参数。确需覆盖时，必须成为 Review proposal/override 的一部分并生成新的 execution config。

用户效果：选择范式后，页面审核的参数、实际 MATLAB/Python 计算参数和报告记录来自同一份配置。

### 1.4 Review 与实际执行参数一致

原风险：Review 只绑定 proposal 文本/对象；批准后如果参数或工具输入变化，旧批准仍可能被误用。

修复：

```text
Proposal + 候选项 + 允许的 overrides
                ↓
        Canonical Execution Config
                ↓
             SHA-256
                ↓
      ReviewRequest 持久化 hash
                ↓
执行前重新 canonicalize → 重新计算 hash → 常量时间语义比较
```

- 新增统一 canonical JSON 和 SHA-256 实现。
- `ReviewRequest.execution_config_hash` 持久化到 SQLite，数据库 schema 升级到 v4，并对旧 Review 回填。
- 批准 Review 时按最终选择与 override 重新计算 hash。
- staged tool 执行前重新生成 canonical execution config；不一致、记录被修改或 proposal hash 不一致时拒绝执行。
- 不同 ReviewKind 只允许白名单字段被覆盖，未知字段不能进入执行配置。

用户效果：用户批准的是将被执行的那一组科学参数，而不是一个可能在后台变化的近似 proposal。

### 1.5 Permission 授权粒度

原风险：授权可能只绑定 `run_id + tool_name`；同一工具第一次安全输入获批后，第二次不同路径或不同参数可能复用授权。

修复：授权键调整为：

```text
run_id + tool_name + canonical_input_hash
```

- 同一 Run、同一工具、规范化输入完全一致时可以复用授权。
- 任一参数变化都会生成不同 policy hash，并重新进入 `PENDING_PERMISSION`。
- schema v4 迁移会删除旧的宽粒度 run/tool grant，避免旧授权被静默扩大。
- `permission_mode=auto` 仍保留为用户显式选择的全局自动许可模式，并继续写审计事件。
- 前端将“系统权限批准”和“科学 Review”分开说明：前者控制工具及其输入范围，后者批准科学参数和数据处理决策。

### 1.6 基础可复现快照

最终 bundle 新增 `provenance.json`，同时写入 manifest，包含：

- `git_commit`
- Python 版本、实现和操作系统平台
- 当前 Python package 完整版本表
- MATLAB 和 EEGLAB 版本（由实际 DatasetVersion metadata 提供；未运行时为 `null`）
- paradigm ID 与配置 hash
- ERP/TFR 完整 analysis protocol 与 protocol hash
- model profile 安全快照和 revision hash（不记录 API key）
- Planner/Verifier prompt hash
- skill 内容 hash

用户效果：报告下载后可以同时获得数据结果、manifest 和执行环境/协议指纹，便于审计“用什么代码、配置、模型和工具生成了结果”。

### 1.7 真实 MATLAB 验证入口

新增默认跳过的 integration test。仅当 `MATLAB_AVAILABLE=true` 且配置 MATLAB、EEGLAB、Clean Rawdata 路径时，测试会创建新的合成 P300 EEGLAB 数据并运行：

```text
recording → continuous → ICA → epoch → ERP → TFR
```

该入口使用真实 `MatlabRunner` 和不可变 DatasetVersion 链，不用 mock 替代科学计算。测试说明同时声明运行环境需要相应 EEGLAB 插件（包括实际 ICA 分类流程所需插件）。

本机本轮没有设置上述真实 MATLAB 环境，因此该测试被正确标记为 skip。这里不把“入口存在”表述为“真实 MATLAB 科学结果已经验证”。

## 2. 修改文件

### 2.1 核心一致性和安全

- `src/eeg_agent/canonical.py`：canonical JSON、input/review config SHA-256。
- `src/eeg_agent/domain/models.py`：取消 sub03 默认值，Review 增加 execution config hash。
- `src/eeg_agent/storage/repository.py`：schema v4、严格父 Run 绑定、Review hash、Permission input hash 与安全迁移。
- `src/eeg_agent/permissions/manager.py`：按 canonical tool input 检查授权。
- `src/eeg_agent/tools/workbench.py`：Review hash 生成和执行前一致性检查。
- `src/eeg_agent/tools/staged.py`：stage/run/artifact/path/hash 校验及各阶段 reviewed config 校验。

### 2.2 范式和科研计算

- `src/eeg_agent/paradigms.py`：ERP/TFR 配置模型及跨字段 schema 验证。
- `config/paradigms/sub03-ui.json`：补全 ERP/TFR 显式参数。
- `config/paradigms/p300-oddball.json`：补全 P300 ERP/TFR 显式参数。
- `src/eeg_agent/tools/analysis.py`：ERP/TFR 只消费范式执行配置；bundle 写入 provenance。
- `matlab/eeg_agent_workbench_from_env.m`：TFR cycles、时间窗和频带汇总配置驱动。

### 2.3 可复现性和模型记录

- `src/eeg_agent/provenance.py`：生成可复现快照。
- `src/eeg_agent/models/openai_compatible.py`：稳定的 prompt 集合 hash。
- `src/eeg_agent/runtime/engine.py`：记录无密钥的 model profile snapshot/revision。

### 2.4 API 和前端

- `src/eeg_agent/api/app.py`：创建 EEG Run 时强制有效 paradigm。
- `frontend/src/api.ts`：Review execution hash 类型。
- `frontend/src/pages/RunCreatePage.tsx`、`frontend/src/pages/UploadPage.tsx`：范式选择和说明。
- `frontend/src/pages/RunWorkspacePage.tsx`、`frontend/src/components/RunTracePanel.tsx`：区分系统 Permission 与科学 Review，显示批准对象和 hash。

### 2.5 测试

- `tests/test_staged_analysis.py`：DatasetVersion/Artifact/hash、review execution config、TFR/ERP staged 行为。
- `tests/test_storage_tools_permissions.py`：细粒度 Permission、Review hash、schema v4 迁移。
- `tests/test_paradigms.py`：范式 schema 和 ERP/TFR 参数约束。
- `tests/test_api_e2e.py`：显式 paradigm 创建行为。
- `tests/test_matlab_full_pipeline_integration.py`：可选真实 MATLAB 全链路入口。
- 前端对应 Vitest：范式选择、路由、Review/Question/Permission 展示和交互回归。

说明：工作区在本轮开始前已经包含 v2.0 产品修复的未提交修改；本轮保留了这些修改，没有 reset、删除或覆盖用户已有工作。

## 3. 架构变化

```mermaid
flowchart LR
    U["用户选择 Paradigm"] --> API["FastAPI 创建 Run"]
    API --> P["ParadigmConfig + schema 校验"]
    P --> A["Agent Harness（架构不变）"]
    A --> R["科学 Proposal"]
    R --> C["Canonical Execution Config"]
    C --> RH["Review SHA-256"]
    RH --> UI["科学 Review UI"]
    UI --> X["Staged Tool 执行前重算 hash"]
    A --> TI["Canonical Tool Input"]
    TI --> PH["Permission policy hash"]
    PH --> PI["系统 Permission UI"]
    PI --> X
    X --> DV["严格 DatasetVersion 父链"]
    DV --> AR["Artifact 路径 + 登记 hash + 磁盘 hash"]
    AR --> M["MATLAB / Python ERP-TFR"]
    M --> B["Final Bundle"]
    P --> PR["provenance.json"]
    A --> PR
    DV --> PR
    PR --> B
```

核心变化属于“执行护栏”和“审计元数据”层，没有更换 Planner、Tool Registry、Runtime Engine 状态机或前后端总体分层。

## 4. 新增测试覆盖

1. DatasetVersion 完整性：跨 Run parent、错误 stage、错误 Artifact 路径、磁盘 hash 不一致、父版本不存在。
2. Paradigm 必选：缺失返回 422；P300 和 sub03 均可成功创建。
3. 科研参数配置：ERP 条件/ROI/统计参数和 TFR time window/bands/cycles/baseline/channels；非法跨字段组合被 schema 拒绝。
4. Review hash：批准后可执行；修改参数失败；不同 execution config 不能复用；篡改持久化 hash 被拒绝。
5. Permission hash：相同 tool input 可复用，不同 input 必须重新授权；旧宽粒度 grant 迁移后失效。
6. Provenance：必需字段存在、manifest 包含 `provenance.json`、协议和配置 hash 可验证。
7. 前端：范式选择、Workspace route、科学 Review、Question、系统 Permission 文案和操作回归。
8. 真实 MATLAB：完整单被试 P300 stage chain 的 opt-in integration test，默认 skip。

## 5. 测试结果

执行结果：

| 检查 | 结果 |
|---|---|
| Backend `pytest`（已含 coverage 门槛） | 130 passed，4 skipped，1 warning |
| Backend branch coverage | 90.12%，通过 90% 门槛 |
| Ruff | All checks passed |
| mypy strict | 46 个 source files，0 issues |
| Frontend `npm test` | 7 个 test files、12 tests 全部通过 |
| Frontend `npm run build` | TypeScript + Vite production build 成功 |
| `git diff --check` | 通过；仅报告 Windows LF/CRLF 提示，无 whitespace error |

4 个 skip 包含需要外部科学运行环境的测试；其中真实 MATLAB 全链路没有在本机执行。唯一 warning 是 Starlette `TestClient` 的 httpx 调用方式弃用提示，不影响本轮结果，但应在后续依赖升级中处理。

## 6. 修复后的科研与用户体验评价

从科研用户角度：选择范式成为显式操作，系统不会在用户不知情时落入 sub03；Review 卡批准的参数与实际执行参数通过 hash 锁定；最终报告可以携带协议和环境快照。

从开发者角度：ERP/TFR 新范式主要通过 JSON + schema 扩展，不再需要在 MATLAB/Python 中复制常量；版本链失败会在靠近数据边界的位置暴露，便于定位。

从产品安全角度：科学审核和系统权限在概念及授权键上分离。工具的不同输入不能借用旧权限，数据文件也不能只凭路径进入下一阶段。

## 7. 剩余风险

### P1：进入真实试运行前必须完成

- **真实 MATLAB/EEGLAB 尚未执行验证。** 需要在固定版本的 MATLAB、EEGLAB、Clean Rawdata、ICLabel 环境运行新增 integration test，并人工核查 ERP/TFR 图形和数值。
- **科学正确性仍需金标准。** 当前自动测试主要验证数据流、配置流和一致性；应使用已发表或人工确认的数据集比对 trial count、ICA 排除、ERP 峰值和 TFR 功率。
- **当前 Git 工作区有未提交修改。** `git_commit` 只能指向基线提交，不能单独代表未提交代码内容。试运行前应创建干净提交/标签；后续可再增加 dirty flag 和 source tree hash。

### P2：试运行期间建议处理

- MATLAB/EEGLAB 版本只有在 runner 将版本写入 DatasetVersion metadata 后才能进入 provenance；配置缺失时字段为 `null`，UI 应显著提示快照不完整。
- `python_packages` 记录当前环境的全部 distribution，信息完整但较大；后续可同时生成最小 lockfile/SBOM。
- prompt/skill 当前记录 hash，不包含可独立恢复的快照；应在 bundle 中增加只读的 prompt/skill snapshot 或已发布版本引用。
- SQLite 和本地文件系统适合单机工作台，但并发写、大文件原子发布、断电恢复仍需压力/故障注入测试。
- 前端已有交互级单测，但尚无浏览器级端到端测试覆盖上传 → Review/Permission → 分析 → 下载。

## 8. 下一阶段建议

1. **冻结试运行环境**：提交当前代码、建立 `v2.1-rc` tag，记录 MATLAB/EEGLAB/插件版本并保存 Python lockfile。
2. **运行真实 MATLAB gate**：设置 `MATLAB_AVAILABLE=true` 执行完整链路，保留测试 bundle；失败不能降级成 mock 通过。
3. **建立科学金标准**：为 P300 和 sub03 各准备至少一个匿名、固定 hash 的验证数据集及人工确认指标容差。
4. **增加可恢复性验证**：测试进程中断、磁盘写失败、重复提交、SQLite 锁竞争和 Artifact 部分写入。
5. **补浏览器 E2E**：覆盖普通用户从范式选择到报告下载的完整主路径及拒绝/修改参数分支。
6. **试运行门槛**：只有当真实 MATLAB gate、金标准指标和 provenance 完整性都通过后，才将版本从“工程硬化完成”提升为“科研试运行验证完成”。

