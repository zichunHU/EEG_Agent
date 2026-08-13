# P300S01_eeg_agent 分析报告

## 数据概览
- 文件: P300S01_eeg_agent.set
- 采样率: 250 Hz
- 通道: FZ, CZ, P3, PZ, P4, PO7, PO8, OZ (8 通道)
- 参考: 原为 common，后重参考为平均参考
- 电极位置: 缺失
- 事件: 类型 1 (标准刺激), 类型 2 (目标刺激)，共计 4200 次，无反应事件
- 范式: P300 Oddball

## 预处理流水线
- 录制版本: version_ee4ce5852f8d444f85cece6cd63adb64 (无裁剪)
- 连续预处理: 0.1-30 Hz 带通滤波，平均参考，无坏道插值，无 ASR。
  - 功率谱密度图: [artifacts/continuous_analysis_psd.png](artifacts/continuous_analysis_psd.png)
- ICA: 8 成分扩展 Infomax，随机种子 20260604。候选剔除成分 IC7 (心脏伪迹概率 0.969)。
  - ICA 候选图: [artifacts/ica_candidates.png](artifacts/ica_candidates.png)
  - IC7 审查图: [artifacts/ica_IC07_review.png](artifacts/ica_IC07_review.png)
- 分段与伪迹剔除: 事件类型 1、2，窗口 [-0.2 0.8]s，基线 [-200 0]ms，幅度阈值 150 µV，联合概率 z 阈值 5。自动标记 225 个坏段，全部批准剔除。
  - 坏段候选图: [artifacts/epoch_candidates.png](artifacts/epoch_candidates.png)

## 行为结果
由于数据中缺少正确反应(10)和错误反应(11)事件，无法计算正确率和反应时间。所有试次均因缺少反应事件而被排除。详见 [artifacts/behavior_39a704e56b_behavior_result.json](artifacts/behavior_39a704e56b_behavior_result.json)。

## ERP 分析
对 ERP 分段数据 (artifacts/epochs_erp_clean.set) 进行计算，参考条件为标准刺激。
- 标准刺激试次数: 3971 (报告值，可能存在偏差)
- 目标刺激试次数: 2226 (报告值，可能存在偏差)
- 未在 P300 时间窗 (0.3-0.6 s) 内自动检测到预定义成分峰值，成分列表为空。
- 条件对比波形: [artifacts/erp_d4c98c5123_erp_conditions.png](artifacts/erp_d4c98c5123_erp_conditions.png)
- 差异波 (目标-标准): [artifacts/erp_d4c98c5123_erp_differences.png](artifacts/erp_d4c98c5123_erp_differences.png)
- 地形图 (0.3, 0.4, 0.5, 0.6 s): [artifacts/erp_d4c98c5123_erp_topographies.png](artifacts/erp_d4c98c5123_erp_topographies.png)
  **注意**: 电极位置缺失，地形图仅为示意性绘制，不具备空间解释能力。

## TFR 分析
对 TFR 分段数据 (artifacts/epochs_tfr_clean.set) 进行了时频分析，频率范围 3-30 Hz，通道 Fz、Cz、Pz，条件 1 和 2。
- theta (4-7 Hz)、alpha (8-12 Hz)、beta (13-30 Hz) 频段功率总结见 [artifacts/tfr_analyze_result.json](artifacts/tfr_analyze_result.json)。
- 各通道条件 1 TFR 图:
  - [artifacts/tfr_Fz_1.png](artifacts/tfr_Fz_1.png)
  - [artifacts/tfr_Cz_1.png](artifacts/tfr_Cz_1.png)
  - [artifacts/tfr_Pz_1.png](artifacts/tfr_Pz_1.png)
- 各通道条件 2 TFR 图:
  - [artifacts/tfr_Fz_2.png](artifacts/tfr_Fz_2.png)
  - [artifacts/tfr_Cz_2.png](artifacts/tfr_Cz_2.png)
  - [artifacts/tfr_Pz_2.png](artifacts/tfr_Pz_2.png)

## 局限性与声明
- 电极坐标缺失，无法进行空间插值或可靠的地形解释。
- 缺少行为反应事件，无法进行 P300 典型行为-ERP 关联分析。
- 自动成分检测未发现 P300 峰值，波形可能因伪迹或信号特征不足而难以辨认。
- 所有结论均为本被试内描述性探索，非群体推断，不构成临床诊断。