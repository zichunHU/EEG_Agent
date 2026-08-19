---
name: eeglab-continuous-preprocessing
description: Create a reproducible derived continuous EEG dataset through the audited EEGLAB and Clean Rawdata entrypoint.
allowed-tools:
  - apply_recording_plan
  - apply_continuous_preprocessing
  - fit_ica
  - apply_ica_decision
  - propose_epochs
  - apply_epoch_decision
---

# 受控分阶段 EEG 处理

仅在用户明确要求生成派生 EEG 数据集或执行后续分析时使用。先使用
`eeglab-dataset-inspection` 检查输入；所有参数必须先由 `recommend_analysis_config`
结合实验说明和数据证据给出值、依据、置信度与备选项，再进入分阶段确认。

未经批准不得修改数据。应用工具必须核对 proposal hash 与父数据版本；ICA 和坏 epoch
候选只能由用户确认后剔除。不得根据事件编号猜测条件语义、正确反应或 ERP 成分。

## 适用与不适用

- 完整流程仅支持 EEGLAB `.set`/`.fdt` 和 BrainVision `.vhdr`/`.vmrk`/`.eeg` 数据包；
  CNT、EDF 与 MAT 只读浏览。
- 工作流依次经过 recording、continuous、ICA 和 epoch 四个门禁。每次批准只适用于
  对应 proposal hash、父数据版本和 Run。
- 连续处理可执行零相位 FIR、参考、已批准的坏通道插值与可选 ASR；ASR 默认关闭。
- ICA 使用高通副本、固定随机种子、实际秩与扩展 Infomax，再把权重迁回分析带宽数据。
  ICLabel 概率只产生候选，不自动删除。
- epoch 候选结合幅度、联合概率、异常通道比例与视觉证据；批准后才剔除。

## 前置条件和安全规则

- 标准坐标只按标签精确匹配。坐标不足时禁止插值、拓扑和相关空间结论，但非空间分析可
  明确降级继续。
- 需要 EEGLAB、FIRfilt、ICLabel、DIPFIT、Clean Rawdata 与 `newtimef`。Clean Rawdata
  通过入口函数和关键参数的运行时 feature probe 判断能力；不得按插件版本字符串误判。
- 自动质控只生成坏通道候选。指定参考通道不可用、实际通道数不足或数据秩不合法时停止。
- 原始上传始终只读；每个派生 `DatasetVersion` 都拥有新的 SET/FDT 和 SHA-256。Action 在
  staging 目录完成，整批 Artifact 成功后原子发布，失败时回滚。

## 配置和解释

- 滤波、参考、坏通道、ASR、ICA 阈值、epoch、baseline、ERP ROI/窗口与 TFR 参数均可
  由用户修改；执行时使用最终批准配置，不使用固定范式 profile。
- 保守起点通常是分析分支 0.1–30 Hz、ICA 分支约 1–30 Hz、ASR 关闭，但必须根据采样率、
  PSD、线噪声、目标频段、原参考与通道覆盖重新推荐。
- Eye/Muscle/Heart/Line/Channel 的 ICLabel 概率达到 0.8 只列入候选。将通道、IC 或 epoch
  剔除以及 QC 图视为可追溯处理证据，不据此单独宣称脑区活动或科学效应。
