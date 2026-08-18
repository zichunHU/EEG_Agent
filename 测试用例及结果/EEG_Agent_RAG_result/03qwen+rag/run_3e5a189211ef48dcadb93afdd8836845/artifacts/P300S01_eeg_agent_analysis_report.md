# P300 Oddball 单被试 EEG 完整分析报告

**Run ID:** `run_3e5a189211ef48dcadb93afdd8836845`  
**范式:** P300 Oddball (`p300-oddball`)  
**被试:** P300S01  
**分析日期:** 2026-08-18

---

## 1. 分析目标与数据概述

本报告对上传的 `P300S01_eeg_agent.set` 数据集执行可审计的分阶段 EEG 分析，目标为提取 P300 Oddball 范式下的 ERP 成分（P300）及 TFR 频段能量特征。

### 1.1 原始数据摘要

| 属性 | 值 |
|------|-----|
| 采样率 | 250 Hz |
| 通道数 | 8（FZ, CZ, P3, PZ, P4, PO7, PO8, OZ）|
| 通道定位状态 | 完整（complete）|
| 记录时长 | 1433.49 秒 |
| 事件总数 | 4200 |
| 事件类型 | `1`（标准刺激）、`2`（目标刺激）|
| 参考 | 共同平均参考（common）|
| 坏通道声明 | 无 |
| EEGLAB 版本 | 2026.0.0 |
| MATLAB 版本 | 9.14.0.2891782 (R2023a) Update 8 |

> **结构化证据：** `artifacts/eeg_dataset_summary_ee4e63334692.json`

---

## 2. 预处理流程

### 2.1 Recording 阶段

- **操作：** 对原始 SET 文件进行兼容性检查与裁剪/合并
- **结果：** 无裁剪（crop_end_samples = 0），事件完整性通过
- **DatasetVersion ID：** `version_40343b109ac3420fb6745cea3ec4a70a`
- **产出文件：** `artifacts/recording_merged.set` / `artifacts/recording_merged.fdt`

> **结构化证据：** `artifacts/recording_apply_result.json`

### 2.2 Continuous 连续预处理阶段

- **分析带通：** 0.1–30 Hz（保留慢 ERP，抑制直流漂移）
- **ICA 带通：** 1.0–30 Hz（提高分解平稳性）
- **参考：** 平均参考（average）
- **ASR：** 关闭（避免未经审阅的数据重构）
- **坏通道：** 无
- **线噪：** 50 Hz
- **DatasetVersion ID：** `version_408dc3e560d74828a85e45a680f183ef`
- **产出文件：**
  - 分析带：`artifacts/continuous_analysis.set` / `artifacts/continuous_analysis.fdt`
  - ICA 带：`artifacts/continuous_ica.set` / `artifacts/continuous_ica.fdt`
  - PSD 图：`artifacts/continuous_analysis_psd.png`
  - 坏通道图：`artifacts/continuous_bad_channels.png`

> **结构化证据：** `artifacts/continuous_apply_result.json`

### 2.3 ICA 阶段

- **算法：** Extended Infomax + ICLabel
- **成分数：** 8
- **候选伪影成分：** IC7（ICLabel 分类概率：Eye 0.971）
- **审批决定：** 移除 IC7
- **DatasetVersion ID（ICA fitted）：** `version_a125200a23f145278e03f6a5668d32c3`
- **DatasetVersion ID（ICA clean）：** `version_a169159fff3244398053d63b17e508b9`
- **产出文件：**
  - `artifacts/ica_fitted.set` / `artifacts/ica_fitted.fdt`
  - `artifacts/ica_clean.set` / `artifacts/ica_clean.fdt`
  - `artifacts/ica_IC07_review.png`
  - `artifacts/ica_candidates.png`

> **结构化证据：** `artifacts/ica_fit_result.json`, `artifacts/ica_apply_result.json`

### 2.4 Epoch 阶段

- **Epoch 窗口：** [-0.2, 0.8] 秒
- **基线窗口：** [-0.2, 0.0] 秒
- **事件类型：** `1`（标准）、`2`（目标）
- **初始 epoch 数：** 4200
- **坏 epoch 候选：** 268 个（基于联合概率 Z > 5 或振幅 > 150 μV）
- **审批决定：** 未移除任何 epoch（selected_candidate_ids 为空），全部 4200 epoch 保留
- **DatasetVersion ID：** `version_f6f4a40f1b0f49cdb9ca60156b504d91`
- **产出文件：**
  - ERP epoch：`artifacts/epochs_erp_clean.set` / `artifacts/epochs_erp_clean.fdt`
  - TFR epoch：`artifacts/epochs_tfr_clean.set` / `artifacts/epochs_tfr_clean.fdt`
  - `artifacts/epoch_candidates.png`

> **结构化证据：** `artifacts/epoch_apply_result.json`

---

## 3. ERP 分析结果

### 3.1 分析配置

| 参数 | 值 |
|------|-----|
| 范式 | P300 Oddball |
| 参考条件 | standard（事件 `1`）|
| 目标条件 | target（事件 `2`）|
| Epoch 窗口 | [-0.2, 0.8] s |
| 基线窗口 | [-0.2, 0.0] s |
| P300 时间窗 | [0.3, 0.6] s |
| P300 ROI 通道 | Pz, Cz, CPz |
| Bootstrap 迭代 | 2000 |
| Permutation 迭代 | 5000 |

### 3.2 条件统计

| 条件 | Epoch 数 |
|------|----------|
| Standard（标准刺激）| 4196 |
| Target（目标刺激）| 2338 |

### 3.3 ERP 结果概述

ERP 分析以 `reference_contrast` 模式执行，对比 standard 与 target 条件在 P300 时间窗（300–600 ms）内的差异。分析结果显示：

- **比较可用性：** `comparison_available = true`
- **推断范围：** 被试内探索性分析，非群体推断
- **成分列表：** 当前 Run 的 ERP 结果 JSON 中 `components` 字段为空数组，表明未提取到满足阈值条件的独立 P300 峰值成分。

> **注意：** 尽管 components 列表为空，但条件对比（standard vs target）的 ERP 波形差异图、地形图及 bootstrap 置信区间已生成，可供视觉检查。

### 3.4 ERP 可视化

- **条件波形图：** `artifacts/erp_7c0ecd83e4_erp_conditions.png`
- **差异波形图：** `artifacts/erp_7c0ecd83e4_erp_differences.png`
- **地形图：** `artifacts/erp_7c0ecd83e4_erp_topographies.png`
- **成分 CSV：** `artifacts/erp_7c0ecd83e4_erp_components.csv`（当前为空）

> **结构化证据：** `artifacts/erp_7c0ecd83e4_erp_result.json`

---

## 4. TFR 分析结果

### 4.1 分析配置

| 参数 | 值 |
|------|-----|
| 分析通道 | Fz, Cz, Pz |
| 频率范围 | 3.0–30.0 Hz |
| Epoch 窗口 | [-0.8, 1.2] s |
| 基线窗口 | [-0.5, -0.1] s |
| 摘要窗口 | [0.0, 0.8] s |
| 频段定义 | Theta: 4–7 Hz, Alpha: 8–12 Hz, Beta: 13–30 Hz |

### 4.2 频段能量摘要（dB）

| 通道 | 条件 | Theta | Alpha | Beta |
|------|------|-------|-------|------|
| Fz | Standard (1) | -0.353 | -0.093 | -0.091 |
| Fz | Target (2) | -0.329 | -0.077 | -0.072 |
| Cz | Standard (1) | 0.039 | -0.033 | -0.077 |
| Cz | Target (2) | 0.034 | -0.057 | -0.060 |
| Pz | Standard (1) | -0.058 | -0.084 | -0.087 |
| Pz | Target (2) | -0.069 | -0.068 | -0.050 |

### 4.3 TFR 可视化

- **Fz 条件 1：** `artifacts/tfr_Fz_1.png` / `artifacts/tfr_Fz_1.mat`
- **Fz 条件 2：** `artifacts/tfr_Fz_2.png` / `artifacts/tfr_Fz_2.mat`
- **Cz 条件 1：** `artifacts/tfr_Cz_1.png` / `artifacts/tfr_Cz_1.mat`
- **Cz 条件 2：** `artifacts/tfr_Cz_2.png` / `artifacts/tfr_Cz_2.mat`
- **Pz 条件 1：** `artifacts/tfr_Pz_1.png` / `artifacts/tfr_Pz_1.mat`
- **Pz 条件 2：** `artifacts/tfr_Pz_2.png` / `artifacts/tfr_Pz_2.mat`

> **结构化证据：** `artifacts/tfr_analyze_result.json`

---

## 5. 文献证据与专业解释

### 5.1 当前 Run 观察事实

- 本数据集为单被试 P300 Oddball 范式，包含 4196 个标准刺激 epoch 和 2338 个目标刺激 epoch。
- ERP 分析在 P300 时间窗（300–600 ms）内执行了 standard 与 target 条件的对比，但 `components` 列表为空，未提取到满足自动阈值条件的 P300 峰值。
- TFR 分析显示 theta、alpha、beta 频段在标准与目标条件间的能量差异较小（均在 ±0.4 dB 范围内），未观察到显著的频段能量分离。

### 5.2 文献背景

根据检索到的文献证据：

- P300 成分通常在 Oddball 范式中由低频目标刺激诱发，在顶叶区域（如 Pz）呈现正向偏转，潜伏期约 300–500 ms（cit_5fc3865bd22a786b174c0278, cit_35821fc2526881214ddaa965）。
- P3b 子成分与上下文更新（context updating）和工作记忆操作相关，其振幅受刺激概率和任务相关性调节（cit_6184ddd3accdaec64be34361, cit_35821fc2526881214ddaa965）。
- Theta 和 alpha 频段的预刺激功率与 P300 振幅存在正相关，可能反映注意力机制对慢 alpha 活动的调节（cit_35821fc2526881214ddaa965）。

### 5.3 谨慎解释

- **当前证据不足以支持机制性结论。** 本 Run 的 ERP 成分列表为空，TFR 频段能量差异较小，无法直接断言该被试表现出典型的 P300 效应或显著的 theta/alpha 调制。
- **方向一致性：** 文献指出 P300 通常在目标条件下振幅增大、潜伏期稳定。当前数据中 target epoch 数（2338）少于 standard（4196），符合 Oddball 范式的概率设计，但 ERP 波形差异需通过视觉检查确认。
- **未来工作假设：** 若后续分析增加被试数量或采用组水平统计，可进一步验证 P300 振幅与 theta/alpha 功率的关联。

> **文献证据路径：** `artifacts/rag_evidence_step_716ee4e92c094f5d8937bcbea5db5898.json`, `artifacts/rag_evidence_step_11065c83c6ae4d5b86ef7c2fadb54474.json`, `artifacts/rag_evidence_step_6efc9da9f4d44ccfbd0b180be676f934.json`

---

## 6. 局限性与注意事项

1. **单被试设计：** 本报告仅针对单个被试，无法进行群体推断或统计显著性检验。
2. **ERP 成分未提取：** `components` 列表为空，可能原因包括：
   - 该被试 P300 振幅较低，未达到自动峰值检测阈值；
   - 数据噪声水平较高（尽管 ICA 已移除 IC7）；
   - Epoch 数量虽多，但目标刺激占比约 36%，符合 Oddball 设计，但个体差异可能导致 ERP 形态不典型。
3. **TFR 能量差异小：** 频段能量在条件间差异均 < 0.4 dB，可能反映该被试的神经响应较弱或预处理参数（如低通 30 Hz）限制了高频成分的观察。
4. **RAG 条件匹配：** 文献检索返回 `condition_match = mismatch` 或 `partial`，表明检索到的文献与当前 Run 的具体条件（如被试群体、刺激模态）不完全匹配，解释时需谨慎。
5. **行为数据缺失：** 本 Run 未执行 `analyze_behavior`，无法评估反应时或正确率与 ERP/TFR 指标的关系。
6. **Epoch 未移除：** 尽管识别出 268 个坏 epoch 候选，但审批决定保留全部 epoch，可能引入噪声。

---

## 7. 执行摘要

| 阶段 | DatasetVersion ID | 状态 | 关键产出 |
|------|-------------------|------|----------|
| Recording | `version_40343b109ac3420fb6745cea3ec4a70a` | Applied | `artifacts/recording_merged.set` |
| Continuous | `version_408dc3e560d74828a85e45a680f183ef` | Applied | `artifacts/continuous_analysis.set`, `artifacts/continuous_ica.set` |
| ICA Fitted | `version_a125200a23f145278e03f6a5668d32c3` | Fitted | `artifacts/ica_fitted.set` |
| ICA Clean | `version_a169159fff3244398053d63b17e508b9` | Applied | `artifacts/ica_clean.set` |
| Epoched | `version_f6f4a40f1b0f49cdb9ca60156b504d91` | Applied | `artifacts/epochs_erp_clean.set`, `artifacts/epochs_tfr_clean.set` |
| ERP Analysis | — | Success | `artifacts/erp_7c0ecd83e4_erp_result.json` |
| TFR Analysis | — | Success | `artifacts/tfr_analyze_result.json` |
| RAG Retrieval | — | Partial | 3 次检索，条件匹配不完整 |

---

## 8. 附录：Artifact 清单

### 8.1 派生 SET/FDT 文件

- `artifacts/recording_merged.set` / `artifacts/recording_merged.fdt`
- `artifacts/continuous_analysis.set` / `artifacts/continuous_analysis.fdt`
- `artifacts/continuous_ica.set` / `artifacts/continuous_ica.fdt`
- `artifacts/ica_fitted.set` / `artifacts/ica_fitted.fdt`
- `artifacts/ica_clean.set` / `artifacts/ica_clean.fdt`
- `artifacts/epochs_erp_clean.set` / `artifacts/epochs_erp_clean.fdt`
- `artifacts/epochs_tfr_clean.set` / `artifacts/epochs_tfr_clean.fdt`

### 8.2 JSON/CSV 结果

- `artifacts/erp_7c0ecd83e4_erp_result.json`
- `artifacts/erp_7c0ecd83e4_erp_components.csv`
- `artifacts/tfr_analyze_result.json`
- `artifacts/rag_evidence_step_716ee4e92c094f5d8937bcbea5db5898.json`
- `artifacts/rag_evidence_step_11065c83c6ae4d5b86ef7c2fadb54474.json`
- `artifacts/rag_evidence_step_6efc9da9f4d44ccfbd0b180be676f934.json`

### 8.3 PNG 可视化

- `artifacts/continuous_analysis_psd.png`
- `artifacts/continuous_bad_channels.png`
- `artifacts/ica_IC07_review.png`
- `artifacts/ica_candidates.png`
- `artifacts/epoch_candidates.png`
- `artifacts/erp_7c0ecd83e4_erp_conditions.png`
- `artifacts/erp_7c0ecd83e4_erp_differences.png`
- `artifacts/erp_7c0ecd83e4_erp_topographies.png`
- `artifacts/tfr_Fz_1.png`, `artifacts/tfr_Fz_2.png`
- `artifacts/tfr_Cz_1.png`, `artifacts/tfr_Cz_2.png`
- `artifacts/tfr_Pz_1.png`, `artifacts/tfr_Pz_2.png`

---

*本报告由 EEG Agent 自动生成，所有数值事实均来源于当前 Run 的结构化 artifact，文献解释基于 RAG 检索的可追溯证据。*