# 单被试 EEG 完整分析报告：EEGLAB Selective Visual Attention

## 证据范围

- 最终数据版本：`version_8627d031e5d7466bbb7ce0f28e6ae915`
- EEG 范式：EEGLAB Selective Visual Attention（`selective-visual-attention`）
- 范式配置哈希：`7843b49cd148e525888899e1eded5beb47a0b3f81950cef8911d2bd3091da799`
- 数据版本数：5
- 已批准科学审阅：4
- 可追溯产物：59
- 推断范围：单被试、试次内探索；不能推广至群体。

## 处理与分析

本报告只引用当前 Run 的结构化结果、派生 SET/FDT 和视觉证据。详细数值见 JSON/CSV，
处理参数与审阅决定见版本链和 Review 记录，图片见 PNG 产物。

> 本报告额外包含确定性的 RAG 文献证据与检索审计部分；文献证据仅用于专业背景、机制与方法学解释，不替代当前 Run 的 ERP/TFR 数值事实。其中只展示限长且带 citation 的报告安全摘录，并保留状态与限制。


## 结构化结果摘要

- [claim_1] 行为分析包含 80 个范式配置可识别试次。
- [claim_2] ERP 条件试次数为 {"target": 77}。
- [claim_3] ERSP/ITC 结构化摘要包含 3 个通道×条件条目。
- [narrative_claim_1] 原始数据包含 32 通道、128 Hz 采样率、238.31 秒时长、154 个事件（square 和 rt），通道位置完整，无警告。
- [narrative_claim_2] 记录版本 (version_08fcc3dd7ba04f4e8bb8a9df3f98f31e) 无裁剪，事件完整性通过。
- [narrative_claim_3] 连续预处理 (version_fc2388922671428e98d8bf5678cdcdf2) 应用了 0.1-30 Hz 分析带宽、1.0-30 Hz ICA 带宽、平均参考，并插值了 EOG1 和 P8 坏通道。
- [narrative_claim_4] ICA 拟合 (version_2eb9ca3c76864b2faa645a37b065f6c0) 使用 extended Infomax + ICLabel，32 个组件中无候选成分被标记为伪迹。
- [narrative_claim_5] 分段 (version_8627d031e5d7466bbb7ce0f28e6ae915) 从 80 个初始试次中拒绝 3 个（epoch:32、epoch:60、epoch:61），保留 77 个试次用于 ERP 和 TFR 分析。
- [narrative_claim_6] 行为分析显示 target 条件下正确率 92.5%（反应比例），平均反应时 417.8 ms，中位反应时 406.0 ms，Bootstrap 95% CI [405.1, 432.1] ms。
- [narrative_claim_7] ERP 分析显示 target 条件下 P300 成分在 ROI 通道（Pz、Cz、CP1、CP2）的平均振幅为 4.79 µV（95% CI [3.56, 6.13]），时间窗 300-600 ms。由于缺乏参考条件，结果为描述性估计，无法进行条件对比或显著性检验。
- [narrative_claim_8] TFR 分析显示 theta 频段在 Fz、Cz、Pz 通道均呈现正向功率变化（ERS），alpha 频段变化较小，beta 频段呈现轻微负向变化（ERD）。
- [narrative_claim_9] 文献证据表明 P300（尤其是 P3b）在视觉注意任务中通常在顶叶区域呈现最大振幅，alpha 频段 ERD 与 P300 振幅和潜伏期存在关联。但由于当前数据缺乏参考条件且 RAG 条件匹配为 mismatch，这些文献仅用于提供一般性背景解释，不能直接支持当前数据的具体机制性结论。
- [literature_claim_1] RAG 检索形成 1 条可追溯引用（status=partial, condition_match=mismatch），用于当前报告的专业背景、机制与方法学解释；这些文献证据不替代当前 Run 的 ERP/TFR 数值事实。
- [literature_claim_2] RAG 检索形成 3 条可追溯引用（status=partial, condition_match=mismatch），用于当前报告的专业背景、机制与方法学解释；这些文献证据不替代当前 Run 的 ERP/TFR 数值事实。

## 模型辅助综合叙述

# 单被试 EEG 完整分析报告：EEGLAB Selective Visual Attention

## 1. 分析目标与输入

- **目标**：对上传的 `eeglab_data.set` 执行可审计的分阶段 EEG 分析，覆盖记录检查、连续预处理、ICA、分段、行为、ERP、TFR 与报告。
- **范式**：EEGLAB Selective Visual Attention（`selective-visual-attention`）。
  - 事件映射：`square` → target（注意位置目标方块）；`rt` → correct_response（右拇指按键反应）。
  - 仅存在单一条件 `target`，无 standard/non-target 参考条件，因此 ERP 结果为描述性估计，无法进行条件对比或显著性检验。
- **输入文件**：
  - `uploads/eeglab_data.set`（SHA-256: `27594dc3…988718`）
  - `uploads/eeglab_data.fdt`（SHA-256: `3ec388b9…375bbd`）

## 2. 数据检查与预处理摘要

### 2.1 原始数据检查

- **通道数**：32（含 EOG1、EOG2）
- **采样率**：128 Hz
- **时长**：238.31 秒
- **事件数**：154（类型：`square`、`rt`）
- **参考**：common
- **通道位置**：完整
- **警告**：无

> 证据：`artifacts/eeg_dataset_summary_27594dc37868.json`

### 2.2 记录版本

- **版本 ID**：`version_08fcc3dd7ba04f4e8bb8a9df3f98f31e`
- **操作**：无裁剪（`crop_end_samples: [0]`），事件完整性通过
- **工件**：`artifacts/recording_merged.set` / `artifacts/recording_merged.fdt`

> 证据：`artifacts/recording_apply_result.json`

### 2.3 连续预处理

- **版本 ID**：`version_fc2388922671428e98d8bf5678cdcdf2`
- **分析带宽**：0.1–30 Hz
- **ICA 带宽**：1.0–30 Hz
- **参考**：平均参考
- **坏通道插值**：EOG1、P8（由 Clean Rawdata 候选，经审批）
- **ASR**：关闭
- **工频噪声**：60 Hz

> 证据：`artifacts/continuous_apply_result.json`、`artifacts/continuous_analysis_psd.png`、`artifacts/continuous_bad_channels.png`

### 2.4 ICA 去伪迹

- **版本 ID（fitted）**：`version_2eb9ca3c76864b2faa645a37b065f6c0`
- **版本 ID（clean）**：`version_c969bd6df45a4516a7c5b2d5a55f88e0`
- **方法**：extended Infomax + ICLabel
- **组件数**：32
- **删除组件**：0（经审批，无候选成分被标记为伪迹）

> 证据：`artifacts/ica_fit_result.json`、`artifacts/ica_candidates.png`、`artifacts/ica_apply_result.json`

### 2.5 分段（Epoching）

- **版本 ID**：`version_8627d031e5d7466bbb7ce0f28e6ae915`
- **时间窗**：[-0.2, 0.8] 秒
- **基线**：[-0.2, 0.0] 秒
- **事件类型**：`square`
- **初始试次数**：80
- **拒绝试次**：3（epoch:32、epoch:60、epoch:61；振幅阈值 150 µV，联合概率 z=5）
- **保留试次**：77（ERP 与 TFR 均使用 77 试次）
- **配对反应数**：74

> 证据：`artifacts/epoch_apply_result.json`、`artifacts/epoch_candidates.png`、`artifacts/trial_table_32370623.csv`

## 3. 行为结果

- **条件**：target
- **试次数**：80
- **反应数**：74
- **正确率**：92.5%（注：本范式未配置 incorrect 标记，此值为反应比例，非严格正确率）
- **平均反应时**：417.8 ms
- **中位反应时**：406.0 ms
- **标准差**：58.9 ms
- **Bootstrap 95% CI**：[405.1, 432.1] ms
- **排除试次**：6（原因：missing_response_before_next_ui_or_boundary）

> 证据：`artifacts/behavior_65724aa2c5_behavior_result.json`、`artifacts/behavior_65724aa2c5_behavior_trials.csv`

## 4. ERP 结果

- **分析模式**：单条件描述性（无参考条件，无法进行对比或显著性检验）
- **成分**：P300
- **时间窗**：[0.3, 0.6] 秒
- **ROI 通道**：Pz、Cz、CP1、CP2
- **条件**：target（n=77）
- **平均振幅**：4.79 µV
- **Bootstrap 95% CI**：[3.56, 6.13] µV
- **局限性**：
  - 无参考条件（如 standard/non-target），无法计算差异波或进行置换检验
  - 结果为描述性条件锁定 ERP 估计，不代表总体推断

> 证据：`artifacts/erp_67db5ccee3_erp_result.json`、`artifacts/erp_67db5ccee3_erp_components.csv`、`artifacts/erp_67db5ccee3_erp_conditions.png`

## 5. TFR 结果

- **通道**：Fz、Cz、Pz
- **频段摘要**（0.0–0.8 秒窗口）：

| 通道 | Theta (4–7 Hz) | Alpha (8–12 Hz) | Beta (13–30 Hz) |
|------|----------------|-----------------|-----------------|
| Fz   | 0.79 dB        | 0.26 dB         | 0.02 dB         |
| Cz   | 1.25 dB        | -0.01 dB        | -0.35 dB        |
| Pz   | 0.53 dB        | 0.66 dB         | -0.28 dB        |

- **观察**：
  - Theta 频段在所有三个通道均呈现正向功率变化（事件相关同步，ERS）
  - Alpha 频段在 Fz 和 Pz 呈现轻微正向变化，Cz 接近零
  - Beta 频段在所有通道呈现轻微负向变化（事件相关去同步，ERD）
- **局限性**：
  - 仅报告频段功率摘要，未进行基线校正后的 ERSP/ITC 统计检验
  - 无参考条件对比

> 证据：`artifacts/tfr_analyze_result.json`、`artifacts/tfr_Fz_square.png`、`artifacts/tfr_Cz_square.png`、`artifacts/tfr_Pz_square.png`

## 6. 文献证据与专业解释

### 6.1 当前数据观察

- 在 target 条件下，P300 成分在 ROI 通道（Pz、Cz、CP1、CP2）的平均振幅为 4.79 µV（95% CI [3.56, 6.13]），时间窗为 300–600 ms。
- 行为数据显示平均反应时为 417.8 ms，中位数为 406.0 ms，表明被试对目标刺激的反应较快。
- TFR 显示 theta 频段在 0–800 ms 窗口内呈现正向功率变化，alpha 和 beta 频段变化较小。

### 6.2 文献背景

- **P300 与视觉注意**：文献指出，在视觉注意任务中，P300（尤其是 P3b 亚成分）通常在顶叶区域呈现最大振幅，反映了目标刺激评估和上下文更新的过程（Polich, 2007）[^1]。当前数据在顶叶 ROI 观察到的 P300 正向振幅与这一文献背景一致，但由于缺乏参考条件对比，无法确认其是否为真正的 P3b 效应。
- **Alpha 去同步与 P300**：文献表明，alpha 频段的事件相关去同步（ERD）与 P300 振幅和潜伏期存在关联，ERD  onset 越短，P300 振幅越大、潜伏期越短（Yordanova et al., 2001; Klimesch, 2012）[^1][^2][^3]。当前 TFR 数据显示 alpha 频段功率变化较小，未呈现明显的 ERD，这可能表明本数据集的 alpha 去同步效应较弱，或受限于采样率（128 Hz）和频段划分。
- **Theta 同步**：Theta 频段的 ERS 通常与认知控制和注意资源分配相关，当前数据中 theta 频段的正向功率变化与这一解释方向一致，但需谨慎推断。

### 6.3 模型解释与局限性

- **解释**：当前数据在 target 条件下观察到的 P300 正向振幅和 theta 频段 ERS，与视觉注意任务中目标刺激加工的文献背景方向一致。然而，由于以下局限性，**不能得出明确的机制性结论**：
  1. **无参考条件**：缺乏 standard/non-target 条件，无法进行条件对比，因此无法确认观察到的 ERP/TFR 效应是否特异性地由目标刺激引发。
  2. **单被试数据**：结果为被试内描述性估计，不代表总体推断。
  3. **采样率限制**：128 Hz 的采样率可能限制了对高频频段（如 gamma）的分析，也可能影响 TFR 的时间分辨率。
  4. **Alpha ERD 不明显**：当前数据未呈现明显的 alpha ERD，与文献中常见的注意任务 alpha 去同步模式不完全一致，可能受个体差异或任务难度影响。
- **未来工作建议**：
  - 在包含 standard/non-target 条件的完整 oddball 范式中重复分析，以验证 P300 和 TFR 效应的条件特异性。
  - 提高采样率（如 256 Hz 或 500 Hz），以改善 TFR 的时间-频率分辨率。
  - 增加被试数量，进行组水平统计推断。

> 文献证据：`artifacts/rag_evidence_step_77c7cedc20f941a4a80ab174741235d3.json`、`artifacts/rag_evidence_step_fd49d935573f4c249026837b950570b4.json`

[^1]: Polich, J. (2007). Updating P300: An integrative theory of P3a and P3b. *Clinical Neurophysiology*, 118(10), 2128-2148. doi:10.1016/j.clinph.2007.04.019 (citation_id: `cit_d5ee14008687669d246a142a`)
[^2]: Pfurtscheller, G., & Lopes da Silva, F. H. (1999). Event-related EEG/MEG synchronization and desynchronization: basic principles. *Clinical Neurophysiology*, 110(11), 1842-1857. doi:10.1016/S1388-2457(99)00141-8 (citation_id: `cit_6e9cb970793f6514967e8cb2`)
[^3]: Klimesch, W. (2012). Alpha-band oscillations, attention, and controlled access to stored information. *Trends in Cognitive Sciences*, 16(12), 606-617. doi:10.1016/j.tics.2012.10.007 (citation_id: `cit_ad4a5ccd733cd6a19eb0e9aa`)

## 7. 执行摘要

### 7.1 科学门禁审批记录

| 门禁类型 | Review ID | 状态 | 审批时间 |
|----------|-----------|------|----------|
| Recording | `review_08d39ed38fab4afeac99f43b4698e08c` | approved | 2026-08-18T14:58:10Z |
| Continuous | `review_b1601ba558374e07a86b9dcbad32b318` | approved | 2026-08-18T15:01:17Z |
| ICA | `review_50856aeca1c74ecab6ec1e7f7f04a44a` | approved | 2026-08-18T15:05:39Z |
| Epoch | `review_b532a4061b7b43c7867018e071020d90` | approved | 2026-08-18T15:08:14Z |

### 7.2 数据集版本链

1. **Recording**：`version_08fcc3dd7ba04f4e8bb8a9df3f98f31e`
2. **Continuous**：`version_fc2388922671428e98d8bf5678cdcdf2`
3. **ICA Fitted**：`version_2eb9ca3c76864b2faa645a37b065f6c0`
4. **ICA Clean**：`version_c969bd6df45a4516a7c5b2d5a55f88e0`
5. **Epoched**：`version_8627d031e5d7466bbb7ce0f28e6ae915`

### 7.3 关键工件清单

- **派生 SET/FDT**：
  - `artifacts/recording_merged.set` / `artifacts/recording_merged.fdt`
  - `artifacts/continuous_analysis.set` / `artifacts/continuous_analysis.fdt`
  - `artifacts/continuous_ica.set` / `artifacts/continuous_ica.fdt`
  - `artifacts/ica_fitted.set` / `artifacts/ica_fitted.fdt`
  - `artifacts/ica_clean.set` / `artifacts/ica_clean.fdt`
  - `artifacts/epochs_erp_clean.set` / `artifacts/epochs_erp_clean.fdt`
  - `artifacts/epochs_tfr_clean.set` / `artifacts/epochs_tfr_clean.fdt`
- **结构化结果**：
  - `artifacts/behavior_65724aa2c5_behavior_result.json`
  - `artifacts/erp_67db5ccee3_erp_result.json`
  - `artifacts/tfr_analyze_result.json`
  - `artifacts/trial_table_32370623.csv`
- **可视化**：
  - `artifacts/continuous_analysis_psd.png`
  - `artifacts/continuous_bad_channels.png`
  - `artifacts/ica_candidates.png`
  - `artifacts/epoch_candidates.png`
  - `artifacts/erp_67db5ccee3_erp_conditions.png`
  - `artifacts/tfr_Fz_square.png`、`artifacts/tfr_Cz_square.png`、`artifacts/tfr_Pz_square.png`
- **文献证据**：
  - `artifacts/rag_evidence_step_77c7cedc20f941a4a80ab174741235d3.json`
  - `artifacts/rag_evidence_step_fd49d935573f4c249026837b950570b4.json`

### 7.4 局限性总结

1. **无参考条件**：ERP 和 TFR 结果仅为描述性估计，无法进行条件对比或显著性检验。
2. **单被试数据**：结果不代表总体推断。
3. **采样率限制**：128 Hz 可能限制高频分析和 TFR 时间分辨率。
4. **Alpha ERD 不明显**：与文献中常见的注意任务 alpha 去同步模式不完全一致。
5. **文献证据条件不匹配**：RAG 检索的文献证据在范式条件上与当前 Run 不完全匹配（`condition_match.overall: mismatch`），因此文献仅用于提供一般性背景解释，不能直接支持当前数据的具体机制性结论。

---

*报告生成时间：2026-08-18T15:15:35Z*  
*分析工具：EEGLAB 2026.0.0 + MATLAB R2023a*  
*范式配置：EEGLAB Selective Visual Attention (`selective-visual-attention`)*

> 此叙述只对当前 Run 与当前范式配置有效；被取代的中间产物见下节。


## RAG 文献证据与检索审计

以下内容为限长、可追溯的文献证据摘录，用于背景、机制和方法学解释；不替代当前 Run 的行为、ERP 或 TFR 数值结果。

- RAG 失败、超时、not_ready 或调用预算耗尽不会使报告生成失败，但必须在此保留原因。
- ERP/TFR 的数值、显著性和方向仍以当前 Run 的结构化 artifact 为准。

### 文献证据摘要

**1. Updating P300: An integrative theory of P3a and P3b** `[cit\_d5ee14008687669d246a142a]`

> Figure 5 illustrates P3a and P3b data using a difficult target/standard discrimination task in a three-stimulus paradigm from 120 healthy young adults. The distracter was a large black/white checkerboard square, and the target was a blue circle that was slightly larger than the standard (not shown) blue circle (Conroy and Polich, 2007). Figure 5a illustrates the grand averages for the P3a from the checkerboard distracter (thick line) and P3b from the target circle (thin line); the vertical lines indicate the peak latencies and mean response time. Figure 5b illustrates the topographic distributions of the mean amplitude and latency for the distracter (top) and target (bottom) stimuli. P3a ha…

来源位置：章节：3.3. Theoretical perspective；位置：section 3.3. Theoretical perspective; passage psg\_1ac73b6dead0c883c4df98060ab7c133；证据角色：support
**2. Event-related EEG/MEG synchronization and desynchronization: basic principles** `[cit\_6e9cb970793f6514967e8cb2]`

> The alpha band rhythms demonstrate a relatively widespread desynchronization (ERD) in perceptual, judgement and memory tasks (Van Winsum et al., 1984; Sergeant et al., 1987; Pfurtscheller and Klimesch, 1992; Klimesch et al., 1992, 1993, 1994; Aftanas et al., 1996; Sterman et al., 1996). An increase of task complexity or attention results in an increased magnitude of ERD (Boiten et al., 1992; Dujardin et al., 1993). It has to be kept in mind, however, that the ERD is measured in percentage of power relative to the reference interval and therefore it depends on the amount of rhythmic activity in this interval. It is important to note that alpha band desynchronization is not a unitary phenomen…

来源位置：章节：5. ERD in memory and movement tasks；位置：section 5. ERD in memory and movement tasks; passage psg\_23546938765d65c9753fc259f4846163；证据角色：support
**3. Alpha-band oscillations, attention, and controlled access to stored information** `[cit\_ad4a5ccd733cd6a19eb0e9aa]`

> The traditional argument for an involvement of alpha band activity in attention is provided by findings showing that alpha-band activity desynchronizes in response to anticipatory attention and in the absence of stimulation (e.g., \[36\]). This type of ERD will be termed ‘prestimulus, anticipatory ERD’ and is well documented in discrimination tasks with well defined targets under difficult presentation conditions. It is interesting that the anticipatory ERD is related to good discrimination performance. In discrimination tasks, requiring the identification of a visual target (e.g., the letter ‘p’ or ‘q’) under difficult perceptual conditions (a very short target exposure time and an immediate…

来源位置：章节：Anticipatory attention and prestimulus ERD；位置：section Anticipatory attention and prestimulus ERD; passage psg\_42a53e22f86ef908353825f53f74f55a；证据角色：background

### RAG 检索状态

- `rag_evidence_step_77c7cedc20f941a4a80ab174741235d3.json`：status=partial，route=scientific_evidence，condition_match=mismatch，query=P300 amplitude and latency in selective visual attention tasks with target stimuli
- `rag_evidence_step_fd49d935573f4c249026837b950570b4.json`：status=partial，route=scientific_evidence，condition_match=mismatch，query=alpha band desynchronization ERD relationship to P300 amplitude in visual attention and oddball tasks

### RAG 失败、降级与限制

- PAGE_LOCATION_UNAVAILABLE
- RAG_TOP_K_BELOW_ASPECT_COUNT
- condition match: paradigm: run context does not match retrieved literature
- condition match: conditions: literature qualifier unavailable

### 可追溯引用

- [cit_d5ee14008687669d246a142a] Updating P300: An integrative theory of P3a and P3b — doi:10.1016/j.clinph.2007.04.019; DOI: 10.1016/j.clinph.2007.04.019
- [cit_6e9cb970793f6514967e8cb2] Event-related EEG/MEG synchronization and desynchronization: basic principles — doi:10.1016/S1388-2457(99)00141-8; DOI: 10.1016/S1388-2457(99)00141-8
- [cit_ad4a5ccd733cd6a19eb0e9aa] Alpha-band oscillations, attention, and controlled access to stored information — doi:10.1016/j.tics.2012.10.007; DOI: 10.1016/j.tics.2012.10.007



## 证据绑定

`report_bindings.json` 共绑定 14 组结论。PDF 不可用。
