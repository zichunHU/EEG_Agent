---
name: erp-analysis
description: Compute a real event-related potential from uploaded EEG markers and produce traceable ERP artifacts.
allowed-tools:
  - analyze_erp
---

# 真实 ERP 分析

仅在 EEG 数据集检查已成功、且工具返回的真实事件标记可用时使用。先激活本 Skill，
再调用 `analyze_erp`。工具会读取事件类型与事件延迟，执行 epoch 分段、基线校正、
事件锁定平均和描述性峰值检测，并生成 `erp_result.json`、`erp_plot.png`、
`erp_report.md`。

- 当前 Run 必须绑定一个已验证的 EEG paradigm configuration。事件编号、条件名称、
  参考条件、epoch/baseline 窗口、ERP 成分和 ROI 只能来自该配置；若真实事件与配置
  不匹配，必须暂停并请用户选择正确范式，不得套用其他实验。
- 默认只选择实际存在且事件数最多的事件类型；若研究目标明确指定事件类型或通道，
  可将真实标签传给 Tool。
- 不存在事件、没有可用 epoch、窗口不完整或 Tool 失败时，必须说明“当前 Run 未执行
  ERP 分析”，不得绘制 P300 或编造潜伏期、幅值、显著性、脑区或临床结论。
- 峰值为指定时间窗内的描述性最大绝对幅值；`confidence` 不是统计显著性或诊断可信度。
- 不修改原始上传数据；仅引用该 Tool 生成的 Artifact。
