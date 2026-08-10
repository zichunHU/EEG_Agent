# P300 Oddball 单被试 EEG 分析报告

## 1. 目标与输入

- **数据集**：`uploads/P300S01_eeg_agent.set`（配套 `P300S01_eeg_agent.fdt`）
- **范式**：P300 Oddball（`p300-oddball`）
- **事件映射**：`1` = standard（参考条件），`2` = target（目标条件）
- **分析目标**：在可审计的分阶段流程下完成连续预处理、ICA 去伪迹、分段、ERP 与 TFR 分析，并输出证据绑定的报告与派生数据。

## 2. 数据概况

| 指标 | 值 |
|---|---|
| 采样率 | 250 Hz |
| 通道数 | 8（FZ, CZ, P3, PZ, P4, PO7, PO8, OZ） |
| 通道坐标 | 缺失（所有 8 个通道均无有效坐标） |
| 时长 | ≈1433.5 s |
| 事件总数 | 4200 |
| 事件类型 | `1`, `2` |
| 参考 | common（原始）；连续预处理后改为 average |
| EEGLAB 版本 | 2019.1 |

> **限制**：通道坐标缺失，因此拓扑图与平均参考的几何解释受限；报告中的拓扑图仅基于现有通道标签，不做源定位或精确脑区推断。

## 3. 预处理流程

### 3.1 Recording

- 对原始 SET/FDT 进行只读检查后，创建不可变 recording DatasetVersion（`version_e2d55a15392e4dbf90fa0adf1aab9576`）。
- 未裁剪（`crop_end_samples = 0`），保留全部 4200 事件。

### 3.2 连续预处理

- 分析带通：0.1–30 Hz；ICA 带通：1–30 Hz。
- 线噪：50 Hz。
- 参考模式：average。
- ASR：关闭。
- 坏通道/插值通道：无。
- 生成 analysis-band 与 ICA-band 两套不可变数据（`version_c7342c60e10a4822b4cfb17088996060`）。

### 3.3 ICA 拟合与决策

- 在 ICA-band 上拟合 extended Infomax + ICLabel，共 8 个成分。
- 候选伪迹成分：IC7（被选为移除）。
- 应用 ICA 决策后保留 7 个成分，生成 ICA-clean 数据（`version_b8bb2ad5699e4e1a9999a554840ae6b0`）。

### 3.4 分段（Epoching）

- 时间窗：[-0.2, 0.8] s；基线：[-0.2, 0.0] s。
- 初始 epoch 数：4200；接受 epoch 数：4200；移除 epoch 数：0。
- 生成 ERP 与 TFR 两套 epoched 数据（`version_76e1acbeb4954e9aa3fb1bd1b3d065b9`）。

## 4. ERP 分析

- **条件计数**：standard = 4196，target = 2338。
- **分析模式**：reference_contrast（以 standard 为参考）。
- **P300 成分配置**：时间窗 [0.3, 0.6] s，ROI 通道 [Pz, Cz, CPz]。
- **推断范围**：被试内探索性分析，非总体推断。
- **可视化**：
  - 条件平均波形：`artifacts/erp_73d5d8edb3_erp_conditions.png`
  - 差异波：`artifacts/erp_73d5d8edb3_erp_differences.png`
  - 拓扑图：`artifacts/erp_73d5d8edb3_erp_topographies.png`

> **说明**：ERP 结果 JSON 中 `components` 列表为空，表明在当前数据与配置下未检测到满足预设阈值的 P300 峰值成分。不得据此推断 P300 潜伏期、幅值或显著性。

## 5. TFR 分析

- **频段**：theta (4–7 Hz)、alpha (8–12 Hz)、beta (13–30 Hz)。
- **通道**：Fz、Cz、Pz。
- **条件**：`1`（standard）、`2`（target）。
- **结果摘要（band power, dB）**：

| 通道 | 条件 | theta | alpha | beta |
|---|---|---|---|---|
| Fz | 1 | -0.288 | -0.071 | -0.090 |
| Fz | 2 | -0.229 | -0.071 | -0.044 |
| Cz | 1 | 0.043 | -0.029 | -0.071 |
| Cz | 2 | 0.045 | -0.052 | -0.045 |
| Pz | 1 | -0.060 | -0.080 | -0.090 |
| Pz | 2 | -0.070 | -0.067 | -0.056 |

- **可视化**：各通道/条件的时频图（`artifacts/tfr_Fz_1.png` 等）。

> **说明**：TFR 结果为描述性频段能量摘要，未进行条件间统计检验，不得解释为显著的能量差异或神经效应。

## 6. 行为分析

- **总试次数**：33（standard = 29，target = 4）。
- **反应事件**：未检测到有效反应（correct/incorrect response 事件缺失）。
- **排除原因**：所有试次均因“missing_response_before_next_ui_or_boundary”被排除。
- **结果**：无法计算正确率、反应时或相关统计量。

> **说明**：行为数据缺失，无法将 ERP/TFR 结果与行为表现关联。报告中的 ERP/TFR 分析仅基于 EEG 信号本身。

## 7. 局限性与注意事项

1. **通道坐标缺失**：所有 8 个通道均无有效坐标，拓扑图与平均参考的几何解释受限，不得进行源定位或精确脑区推断。
2. **行为数据缺失**：无有效反应事件，无法计算行为指标或与 EEG 结果关联。
3. **ERP 成分未检出**：当前配置下 `components` 列表为空，不得推断 P300 潜伏期、幅值或显著性。
4. **TFR 为描述性摘要**：未进行条件间统计检验，不得解释为显著效应。
5. **单被试分析**：推断范围为被试内探索性，非总体推断。

## 8. 执行摘要

| 阶段 | DatasetVersion ID | 关键 Artifact |
|---|---|---|
| Recording | `version_e2d55a15392e4dbf90fa0adf1aab9576` | `artifacts/recording_merged.set` |
| Continuous | `version_c7342c60e10a4822b4cfb17088996060` | `artifacts/continuous_analysis.set`, `artifacts/continuous_ica.set` |
| ICA Fitted | `version_9796f7ca77e6463891db4a63fcf9bb97` | `artifacts/ica_fitted.set` |
| ICA Clean | `version_b8bb2ad5699e4e1a9999a554840ae6b0` | `artifacts/ica_clean.set` |
| Epoched | `version_76e1acbeb4954e9aa3fb1bd1b3d065b9` | `artifacts/epochs_erp_clean.set`, `artifacts/epochs_tfr_clean.set` |

所有科学门禁（recording、continuous、ICA、epoch）均经用户审批后执行，流程完整可追溯。
