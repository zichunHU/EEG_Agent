# sub04 UI 错误类型实验 EEG 分析报告

## 1. 分析目标与输入

- **被试**：sub04
- **范式**：UI 错误类型实验（原 sub03），paradigm_id = `sub03-ui`
- **目标**：对上传的 BrainVision 数据（sub04.vhdr/eeg/vmrk）执行可审计的分阶段 EEG 分析，包括连续预处理、ICA、分段、行为学、ERP 与 TFR，并生成证据绑定的最终报告。
- **参考条件**：`correct_ui`（事件码 21）
- **比较条件**：`semantic_error`（22）、`attribute_error`（23）、`structure_error`（24）、`missing_information`（25）
- **反应事件**：正确反应 201，错误反应 202

## 2. 数据检查与预处理摘要

### 2.1 原始数据检查

- **采样率**：500 Hz
- **通道数**：35（32 个 EEG + 3 个辅助运动通道 x_dir/y_dir/z_dir）
- **时长**：2534.32 秒
- **事件数**：962
- **事件类型**：boundary, 11, 12, 21, 22, 23, 24, 25, 201, 202
- **通道位置状态**：部分（x_dir/y_dir/z_dir 无有效位置，符合预期）
- **参考**：common
- **证据路径**：`artifacts/eeg_dataset_summary_1d16ab34e5db.json`

### 2.2 Recording 阶段

- **操作**：crop_merge（无需裁剪）
- **版本 ID**：`version_a0352e916cbf497ba6bc8ae9d151e9a6`
- **证据路径**：`artifacts/recording_apply_result.json`

### 2.3 连续预处理

- **高通**：0.1 Hz（分析）/ 1.0 Hz（ICA）
- **低通**：30.0 Hz
- **工频噪声**：50 Hz
- **参考**：双乳突（TP9, TP10）
- **辅助通道移除**：x_dir, y_dir, z_dir
- **插值坏通道**：F7, FC1, CP5, P8, O2, Oz, O1, Cz（共 8 个）
- **ASR**：关闭
- **数值秩**：31
- **版本 ID**：`version_d1fc02a2aac049b1bf1f01355e0f4440`
- **证据路径**：`artifacts/continuous_apply_result.json`, `artifacts/continuous_analysis_psd.png`, `artifacts/continuous_bad_channels.png`

### 2.4 ICA 去伪迹

- **算法**：extended Infomax + ICLabel
- **ICA 采样率**：250 Hz
- **成分总数**：31
- **候选伪迹成分**：IC2（Other 77.8%）、IC3（Eye 99.8%）、IC7（Eye 89.4%）
- **移除成分**：IC2, IC3, IC7
- **剩余成分**：28
- **版本 ID**：`version_66dd3b52d0494c00810407734e587934`（ICA fitted）→ `version_7854e3e57ddd4ac4adbfbc8c510ff7e0`（ICA clean）
- **证据路径**：`artifacts/ica_fit_result.json`, `artifacts/ica_IC02_review.png`, `artifacts/ica_IC03_review.png`, `artifacts/ica_IC07_review.png`, `artifacts/ica_candidates.png`, `artifacts/ica_apply_result.json`

### 2.5 分段（Epoching）

- **时间窗**：[-0.2, 1.0] 秒
- **基线**：[-200, 0] ms
- **振幅阈值**：±150 µV
- **联合概率 z 阈值**：5
- **初始试次数**：240
- **排除试次数**：40（约 16.7%）
- **保留试次数**：200（ERP 与 TFR 各 200）
- **版本 ID**：`version_b4468862de834fa0ab39fb0c7800eeef`
- **证据路径**：`artifacts/epoch_apply_result.json`, `artifacts/epoch_candidates.png`, `artifacts/trial_table_67c0230d.csv`

## 3. 行为学结果

行为学分析在 ICA 清洁后的连续数据上执行，以保留完整的反应标记与反应时。

| 条件 | 试次数 | 正确数 | 错误数 | 正确率 | 反应时均值 (ms) | 反应时中位数 (ms) | 反应时 SD (ms) | 95% Bootstrap CI (ms) |
|------|--------|--------|--------|--------|-----------------|-------------------|----------------|----------------------|
| correct_ui | 48 | 46 | 2 | 95.8% | 3763 | 3484 | 663 | [3585, 3958] |
| semantic_error | 48 | 43 | 5 | 89.6% | 3806 | 3442 | 1091 | [3567, 4164] |
| attribute_error | 48 | 46 | 2 | 95.8% | 3695 | 3553 | 401 | [3581, 3812] |
| structure_error | 48 | 23 | 25 | 47.9% | 3683 | 3616 | 389 | [3570, 3793] |
| missing_information | 48 | 47 | 1 | 97.9% | 3565 | 3465 | 298 | [3486, 3651] |

**关键观察**：
- `structure_error` 条件的正确率显著低于其他条件（47.9% vs. 89.6%–97.9%），表明被试在识别结构错误时存在明显困难。
- 各条件的反应时均值在 3565–3806 ms 之间，`semantic_error` 的反应时略长且变异性最大（SD = 1091 ms）。
- 所有条件的反应率均为 100%，无缺失反应。

**证据路径**：`artifacts/behavior_707a5add4b_behavior_result.json`, `artifacts/behavior_707a5add4b_behavior_trials.csv`

## 4. ERP 结果

ERP 分析在 epoched 清洁数据集上执行，采用参考对比策略（reference = `correct_ui`）。

### 4.1 成分摘要（各条件 vs. correct_ui）

| 成分 | 条件 | 均值差 (µV) | Cohen's d | 95% Bootstrap CI (µV) | 探索性 p (Holm 校正后) |
|------|------|-------------|-----------|----------------------|----------------------|
| P1 | semantic_error | 0.20 | 0.01 | [-6.17, 7.28] | 1.0 |
| P1 | attribute_error | -2.48 | -0.18 | [-8.71, 3.81] | 1.0 |
| P1 | structure_error | 0.62 | 0.04 | [-5.32, 6.82] | 1.0 |
| P1 | missing_information | -0.61 | -0.04 | [-8.36, 7.50] | 1.0 |
| N1 | semantic_error | -2.01 | -0.10 | [-10.28, 6.37] | 1.0 |
| N1 | attribute_error | -4.43 | -0.26 | [-12.28, 2.63] | 1.0 |
| N1 | structure_error | 1.37 | 0.08 | [-6.55, 8.50] | 1.0 |
| N1 | missing_information | -1.53 | -0.08 | [-10.42, 7.34] | 1.0 |
| P2 | semantic_error | -0.84 | -0.04 | [-11.06, 8.89] | 1.0 |
| P2 | attribute_error | -4.91 | -0.21 | [-15.11, 4.87] | 1.0 |
| P2 | structure_error | 5.65 | 0.26 | [-4.11, 15.00] | 1.0 |
| P2 | missing_information | -2.93 | -0.11 | [-16.19, 9.97] | 1.0 |
| N2 | semantic_error | -3.66 | -0.14 | [-15.02, 8.14] | 1.0 |
| N2 | attribute_error | -5.60 | -0.21 | [-17.78, 5.64] | 1.0 |
| N2 | structure_error | 4.96 | 0.19 | [-6.75, 16.98] | 1.0 |
| N2 | missing_information | -6.40 | -0.21 | [-19.54, 7.13] | 1.0 |
| N400 | semantic_error | -2.47 | -0.09 | [-14.07, 9.64] | 1.0 |
| N400 | attribute_error | -6.76 | -0.25 | [-18.77, 4.90] | 1.0 |
| N400 | structure_error | 4.46 | 0.16 | [-7.74, 15.83] | 1.0 |
| N400 | missing_information | -3.83 | -0.12 | [-17.65, 9.68] | 1.0 |
| P3b_LPC | semantic_error | -5.00 | -0.15 | [-19.55, 10.34] | 1.0 |
| P3b_LPC | attribute_error | -12.90 | -0.37 | [-29.99, 1.74] | 1.0 |
| P3b_LPC | structure_error | 5.68 | 0.17 | [-9.08, 20.58] | 1.0 |
| P3b_LPC | missing_information | -4.39 | -0.13 | [-20.19, 10.78] | 1.0 |
| late_occipital | semantic_error | -6.35 | -0.20 | [-19.73, 7.81] | 1.0 |
| late_occipital | attribute_error | -9.97 | -0.35 | [-23.21, 2.44] | 1.0 |
| late_occipital | structure_error | 0.10 | 0.00 | [-12.15, 12.38] | 1.0 |
| late_occipital | missing_information | -7.57 | -0.26 | [-20.42, 4.53] | 1.0 |

**关键观察**：
- 所有 ERP 成分在所有条件下与参考条件（correct_ui）的差异均未达到统计显著性（Holm 校正后 p = 1.0）。
- `attribute_error` 在多个晚期成分（N400、P3b_LPC、late_occipital）上呈现较大的负向趋势（Cohen's d 范围 -0.25 至 -0.37），但 bootstrap 置信区间均包含零。
- `structure_error` 在 P2、N2、P3b_LPC 上呈现正向趋势（Cohen's d 范围 0.16 至 0.26），但同样未达到统计显著性。
- 本分析为单被试探索性分析，不进行总体推断。

**证据路径**：`artifacts/erp_b35d17f739_erp_result.json`, `artifacts/erp_b35d17f739_erp_components.csv`, `artifacts/erp_b35d17f739_erp_conditions.png`, `artifacts/erp_b35d17f739_erp_differences.png`, `artifacts/erp_b35d17f739_erp_topographies.png`

## 5. TFR 结果

TFR 分析在 epoched 清洁数据集上执行，计算 theta（4–7 Hz）和 alpha（8–12 Hz）频段的 ERSP/ITC。

### 5.1 频段功率摘要（dB）

| 通道 | 条件 | Theta (dB) | Alpha (dB) |
|------|------|------------|------------|
| Fz | correct_ui (21) | 0.43 | -0.98 |
| Fz | semantic_error (22) | -0.16 | -0.32 |
| Fz | attribute_error (23) | 0.24 | -0.33 |
| Fz | structure_error (24) | 1.13 | 0.04 |
| Fz | missing_information (25) | -0.24 | -0.63 |
| Pz | correct_ui (21) | -0.52 | -0.02 |
| Pz | semantic_error (22) | 0.40 | -0.21 |
| Pz | attribute_error (23) | 0.32 | 0.04 |
| Pz | structure_error (24) | 0.30 | -0.31 |
| Pz | missing_information (25) | 0.09 | -0.12 |
| Oz | correct_ui (21) | -0.60 | -0.36 |
| Oz | semantic_error (22) | 0.50 | 0.12 |
| Oz | attribute_error (23) | 0.38 | 0.33 |
| Oz | structure_error (24) | -0.09 | -0.18 |
| Oz | missing_information (25) | 0.26 | -0.48 |

**关键观察**：
- `structure_error` 在 Fz 通道引发最大的 theta 功率增加（1.13 dB），提示该条件可能涉及更高的认知控制需求。
- `semantic_error` 和 `attribute_error` 在 Oz 通道引发 alpha 功率增加（0.50 dB 和 0.38 dB），可能与语义/属性加工过程中的视觉注意调节有关。
- 本分析未执行频段功率的统计检验，上述观察仅为描述性趋势。

**证据路径**：`artifacts/tfr_analyze_result.json`, `artifacts/tfr_Fz_21.png` – `artifacts/tfr_Pz_25.png`（共 15 张 TFR 图）

## 6. 文献证据与专业解释

本节基于两次 RAG 检索结果，为当前 Run 的观察提供文献背景。文献证据仅用于专业背景解释，不改变当前 Run 的统计事实。

### 6.1 ERP 成分的文献背景

当前 Run 的 ERP 分析未发现任何条件间的显著差异（Holm 校正后 p = 1.0）。文献表明，N400 成分通常反映语义整合难度，其振幅在语义违规条件下增大 [cit_9bd8f0fa919c50dfa53f8a91, cit_b35edee4712ec77405fe350b, cit_81c7318553f33b2dad56ea43]。P3b/LPC 成分则与上下文更新和决策加工相关 [cit_9bd8f0fa919c50dfa53f8a91]。当前数据中 `attribute_error` 在 N400 和 P3b_LPC 上呈现较大的负向趋势，但 bootstrap 置信区间包含零，无法得出统计显著的结论。这些趋势的方向与文献中语义/属性加工困难的预期一致，但当前证据不足以支持机制性解释。

### 6.2 TFR 频段功率的文献背景

文献表明，额叶中线 theta（FMH）活动与认知控制需求密切相关，在冲突、错误和 novelty 条件下通常增加 [cit_82f6a1eafaeb94073f6132e7, cit_6d9176845b6f90150455c7aa, cit_661ab3bb4f9d5d8a13f3d526]。当前 Run 中 `structure_error` 在 Fz 通道引发最大的 theta 功率增加（1.13 dB），这一观察与文献中 FMH 反映控制需求的观点方向一致。然而，当前数据为单被试探索性分析，未执行统计检验，且文献检索的条件匹配为 partial（paradigm 和 population  qualifier unavailable），因此不能将当前观察直接解释为认知控制需求增加的证据。

Alpha 频段的功率变化通常与视觉注意和抑制加工有关 [cit_6d9176845b6f90150455c7aa]。当前数据中 `semantic_error` 和 `attribute_error` 在 Oz 通道引发 alpha 功率增加，这一趋势的方向与文献中视觉注意调节的预期一致，但同样缺乏统计显著性支持。

### 6.3 文献证据的局限性

- 两次 RAG 检索的 `rag_status` 均为 `partial`，`condition_match` 为 `partial`（paradigm 和 population qualifier unavailable）。
- 文献检索未找到直接针对 UI 错误类型实验的 HCI 证据（警告：`RAG_NO_DIRECT_UI_HCI_EVIDENCE`）。
- 文献证据仅用于提供专业背景，不能将当前 Run 的非显著趋势转化为显著性或机制性结论。
- 当前 Run 的 ERP 和 TFR 结果均为单被试探索性分析，不进行总体推断。

**文献证据路径**：`artifacts/rag_evidence_step_0e2a8d35eb9049f2bbed49ed741b8899.json`, `artifacts/rag_evidence_step_90fee45f82b24399977ca76a3fb9b33a.json`

## 7. 局限性

1. **单被试设计**：本分析为单被试探索性分析，不进行总体推断。所有统计检验均为 within-subject exploratory，bootstrap 和 permutation 检验仅用于描述当前数据的变异性。
2. **ERP 统计不显著**：所有 ERP 成分在所有条件下与参考条件的差异均未达到统计显著性（Holm 校正后 p = 1.0）。观察到的趋势不能解释为可靠的效应。
3. **TFR 未执行统计检验**：TFR 分析仅提供描述性的频段功率摘要，未执行条件间的统计比较。
4. **坏通道插值比例较高**：8 个通道被插值（占 32 个 EEG 通道的 25%），可能影响空间分辨率和源定位精度。
5. **试次排除率**：40 个试次被排除（16.7%），排除率在各条件间分布不均，可能引入偏差。
6. **文献证据匹配不完整**：RAG 检索的条件匹配为 partial，未找到直接针对 UI 错误类型实验的文献证据。文献解释仅作为专业背景，不能替代当前数据的统计证据。
7. **ASR 关闭**：自动伪迹去除（ASR）被关闭，可能残留部分瞬态伪迹。

## 8. 执行摘要

| 阶段 | 版本 ID | 状态 | 关键参数 |
|------|---------|------|----------|
| Recording | version_a0352e916cbf497ba6bc8ae9d151e9a6 | applied | 无裁剪 |
| Continuous | version_d1fc02a2aac049b1bf1f01355e0f4440 | applied | 0.1–30 Hz, 双乳突参考, 8 通道插值 |
| ICA fitted | version_66dd3b52d0494c00810407734e587934 | fitted | 31 成分, extended Infomax + ICLabel |
| ICA clean | version_7854e3e57ddd4ac4adbfbc8c510ff7e0 | applied | 移除 IC2, IC3, IC7 |
| Epoched | version_b4468862de834fa0ab39fb0c7800eeef | applied | 200 试次保留, 40 排除 |
| Behavior | — | success | 240 试次, 5 条件 |
| ERP | — | success | 7 成分, 5 条件 + all_errors 聚合 |
| TFR | — | success | theta/alpha, Fz/Pz/Oz |

**最终数据集版本**：`version_b4468862de834fa0ab39fb0c7800eeef`

**报告生成时间**：2026-08-18

**EEGLAB 版本**：2026.0.0

**MATLAB 版本**：9.14.0.2891782 (R2023a) Update 8
