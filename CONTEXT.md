# EEG Agent

EEG Agent 负责把用户的 EEG 实验材料转化为受控、可恢复、可审计的分析 Run。

## Language

**Run**:
一次持久化的用户目标执行，包含输入、步骤、授权、事件和产物。
_Avoid_: Task, Workflow, Session

**Skill**:
项目内可信的分析指南；只在模型显式激活后进入当前 Run 上下文，本身不执行操作。
_Avoid_: Plugin, Tool, Prompt file

**Tool**:
具有输入输出 schema、权限等级和执行边界的可调用能力。
_Avoid_: Skill, Action

**Observation**:
一次 Tool 或 Skill 激活产生的结构化结果，可表示成功、错误或拒绝。
_Avoid_: Raw output, Thought

**Artifact**:
由 Run 生成、带路径、哈希和来源步骤的可下载文件。
_Avoid_: Output file, Attachment

**Evidence Fact**:
从用户材料中确定性提取的结构化事实；缺失字段保持未知。
_Avoid_: Model claim, Interpretation

**Capability**:
系统向用户声明的能力及其 `available`、`unconfigured` 或 `unavailable` 状态。
_Avoid_: Placeholder tool, Mock feature

