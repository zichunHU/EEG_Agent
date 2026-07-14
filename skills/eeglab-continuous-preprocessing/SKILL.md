---
name: eeglab-continuous-preprocessing
description: Create a reproducible derived continuous EEG dataset through the audited EEGLAB and Clean Rawdata entrypoint.
allowed-tools:
  - preprocess_continuous_eeg
---

# 受控连续 EEG 预处理

仅在用户明确要求对连续/静息态 EEG 生成派生预处理数据集时使用。先使用
`eeglab-dataset-inspection` 检查输入，再向用户说明将执行的 profile 和参数；所有最终
参数必须出现在 `preprocess_continuous_eeg` 的确认请求中。

## 适用与不适用

- 仅支持上传的 EEGLAB `.set` 或 BrainVision `.vhdr` 连续数据，以及完整伴随文件。
- 唯一支持的 profile 为 `continuous-qc-v1`：0.5–45 Hz 内的带通、自动坏通道处理、
  球面插值和重参考。
- 默认参数为 1–45 Hz、平均参考、5 秒平线、0.8 通道相关阈值、4 线噪声阈值。
- 不执行 ASR、时间窗剔除、ICA、epoch、ERP、时频分析或任意 MATLAB 代码。

## 前置条件和安全规则

- 必须有完整、有效的通道位置；缺失或无效时请求用户补充，绝不猜测标准蒙太奇。
- 需要已配置 EEGLAB、Clean Rawdata 2.91+、Signal Processing Toolbox 与 FIRfilt。
- 自动质控后不足 4 个通道时停止。若指定参考通道被判为坏通道，停止并让用户更换参考
  或调整阈值。
- 原始上传始终只读；只下载并引用 Tool 生成的 Artifact。每次处理都会生成不可覆盖的
  SET/FDT、JSON、Markdown 和两张 QC 图。

## 配置和解释

- 支持覆盖高/低截止频率、参考模式、指定参考通道、平线时长、相关阈值和线噪声阈值。
  高、低截止必须满足 `0.5 ≤ highpass < lowpass ≤ 45`。
- 参考可为 `average`、`keep_existing` 或 `channels`；后者必须给出数据中存在的通道标签。
- 将通道移除、插值和 QC 图视为可追溯的处理观察，不要据此宣称脑区活动、伪迹来源或
  科学效应。明确说明未执行的处理步骤。
