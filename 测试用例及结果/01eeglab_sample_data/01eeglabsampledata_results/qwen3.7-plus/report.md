# 目标锁定描述性 ERP/TFR 分析报告

## 1. 分析目标与输入

- **目标**：对上传的 EEGLAB 数据集执行目标锁定（square -> target）的描述性 ERP 与 TFR 分析。
- **事件映射**：`square` -> target，`rt` -> response；忽略无法确认的事件。
- **范式配置**：P300 Oddball（p300-oddball）。
- **输入数据**：`uploads/eeglab_data.set` + `uploads/eeglab_data.fdt`（32 通道，128 Hz，238.3 秒，154 个事件）。

## 2. 数据检查与预处理摘要

### 2.1 数据检查
- **通道数**：32（含完整通道位置）
- **采样率**：128 Hz
- **事件类型**：`square`（目标）、`rt`（反应）
- **参考**：common（原始）

### 2.2 预处理流程
| 步骤 | 操作 | 结果 |
|------|------|------|
| 记录合并 | 无裁剪 | `version_69ffccecb8b04cbb83b78e2e44fdddc6` |
| 连续预处理 | 高通 0.1 Hz，低通 30 Hz，平均参考，插值 P8 | `version_48a8ab5c24d5429dab7aac4137d42c6a` |
| ICA 拟合 | Extended Infomax + ICLabel | `version_9163231b95474a059c353ea77cb200d0` |
| ICA 决策 | 移除 IC2（眼电候选） | `version_12019738d2814bf5a8ae83735968faf5` |
| 分段 | 目标锁定 epoch [-0.2, 0.8] s，基线 [-0.2, 0.0] s | `version_ce76f8a3f9d240bebd3c46d5261de287` |

### 2.3 分段结果
- **初始 epoch 数**：80
- **接受 epoch 数**：80（无自动拒绝）
- **TFR epoch 数**：80

## 3. ERP 分析结果

### 3.1 分析模式
由于数据中仅存在 `square`（目标）事件，缺少 `standard`（标准）条件，分析以**单条件描述性模式**运行，无法进行条件对比或显著性检验。

### 3.2 P300 成分描述
| 指标 | 值 |
|------|-----|
| 成分 | P300 |
| 条件 | target（square） |
| ROI 通道 | Pz, Cz, CPz |
| 时间窗 | [0.3, 0.6] s |
| 平均幅值 | 5.61 µV |
| 95% Bootstrap CI | [4.26, 7.03] µV |
| 试次数 | 80 |

### 3.3 ERP 可视化
- **条件平均波形**：`artifacts/erp_05a5291742_erp_conditions.png`

## 4. TFR 分析结果

### 4.1 频段能量摘要（target 条件，0–0.8 s 窗口）

| 通道 | Theta (4–7 Hz) | Alpha (8–12 Hz) | Beta (13–30 Hz) |
|------|----------------|-----------------|-----------------|
| Fz | 0.835 dB | 0.223 dB | 0.399 dB |
| Cz | 0.945 dB | -0.091 dB | -0.041 dB |
| Pz | 0.501 dB | 0.618 dB | -0.293 dB |

### 4.2 TFR 可视化
- **Fz**：`artifacts/tfr_Fz_square.png`
- **Cz**：`artifacts/tfr_Cz_square.png`
- **Pz**：`artifacts/tfr_Pz_square.png`

## 5. 局限性说明

1. **无标准条件对比**：数据中仅包含目标事件（`square`），缺少标准刺激（`standard`），因此无法计算 target vs. standard 的差异波、效应量或统计显著性。
2. **描述性结果**：P300 幅值为单条件描述性估计，不代表与基线或标准条件的统计差异。
3. **试次数量**：80 个目标试次来自单被试连续记录，结果不可推广至总体。
4. **事件映射限制**：`rt` 事件未用于 ERP 分段（仅作为反应标记），行为分析未执行。
5. **预处理参数**：低通 30 Hz 限制了高频 TFR 分析；ICA 仅移除 1 个成分（IC2），残留伪迹可能性需结合 QC 图评估。

## 6. 执行摘要

| 项目 | 值 |
|------|-----|
| Run ID | `run_e10bd5c509c741d5a07d3f773c1849e2` |
| 最终 DatasetVersion | `version_ce76f8a3f9d240bebd3c46d5261de287` |
| ERP 分析 Artifact | `artifacts/erp_05a5291742_erp_result.json` |
| TFR 分析 Artifact | `artifacts/tfr_analyze_result.json` |
| 报告生成时间 | 2026-08-03 |

---
*本报告由 EEG Agent 自动生成，所有数值均来源于工具输出的结构化证据，未进行主观推断。*
