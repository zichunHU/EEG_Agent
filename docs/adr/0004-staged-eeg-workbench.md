# ADR 0004：通用单被试 EEG 分阶段工作台

状态：Accepted

## 决策

EEGLAB 是 SET/FDT 与 BrainVision 完整处理的权威后端；MNE 只负责读取、浏览和辅助分析。
CNT、EDF、MAT 维持只读。系统不提供 AI4UI 或任何实验范式的固定参数，而按以下证据顺序生成
`RecommendedAnalysisConfig`：

1. 用户明确提供的实验说明、事件语义与目标；
2. 数据采样率、参考、通道覆盖/坐标、事件分布、PSD 与线噪声；
3. 保守 ERP/TFR 默认值。

每个建议值必须包含依据、置信度和备选项。不得从事件编号猜测条件、正确反应或 ERP 成分。

## 门禁与不可变性

数据依次经过 recording、continuous、ICA、epoch 四个门禁。Proposal 使用规范 JSON 的
SHA-256 标识；应用阶段必须同时验证批准状态、proposal hash 和父 `DatasetVersion`。过期批准、
未知候选或跨 Run 决定均被拒绝。原始数据和派生版本不可覆盖；Artifact 数据包原子发布，失败
回滚。

## 视觉边界

模型 Profile 明确声明 text/image 输入。图片必须来自当前 Run，最多选择四张。只有当前 Profile、
授权来源类型和选中图片全部匹配时，Planner 才收到多模态内容；切换 Profile 必须重新授权。
`render_eeg_window` 只渲染必要通道和最多 30 秒窗口，不把完整 EEG 二进制发送给模型。

## 报告边界

报告只输出 Markdown。关键结论必须绑定结构化结果或 Run 内视觉证据，并在
`report_bindings.json` 中记录。最终清单使用 SHA-256；PDF 明确为 unavailable。
