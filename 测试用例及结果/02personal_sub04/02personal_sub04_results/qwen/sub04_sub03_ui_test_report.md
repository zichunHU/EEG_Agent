# sub04 BrainVision / sub03-ui 完整网页验收报告

## 1. 验收结论

- **Run ID**：`run_c5c5dc7cd70a4bf78de81d4431acd56e`
- **最终状态**：`completed`
- **模型**：`qwen3.7-plus`
- **Provider**：`openai_compatible`
- **范式**：`sub03-ui`
- **输入**：`sub04.vhdr`、`sub04.eeg`、`sub04.vmrk`
- **总时长**：约 1 小时 02 分（2026-08-04 23:05:16–00:07:17，按 Run 持久化时间）
- **Artifact 数量**：86
- **DatasetVersion 数量**：5

本次通过真实网页上传、创建 Run、Permission/Review 卡片审批和继续执行，完成 BrainVision 三件套的完整 EEG 工作流。没有手动创建 Artifact、修改数据库状态或绕过 Agent 工具执行。

## 2. 数据与配置

- 原始检查：35 通道（32 EEG + x/y/z 辅助通道）、500 Hz、1,267,160 点、约 42.24 分钟、962 个事件。
- Recording Review 采用系统建议裁剪，生成 1,048,086 点、约 34.94 分钟、802 个事件的 recording 版本。
- 事件映射：11=prompt、12=fixation、21=correct_ui、22=semantic_error、23=attribute_error、24=structure_error、25=missing_information、201=correct_response、202=incorrect_response；BrainVision `Stimulus/S` 已由后端 MATLAB normalization 统一。
- Epoch：`[-0.2, 1.0] s`，baseline `[-0.2, 0] s`，条件 21–25，共 200 个 epoch。

## 3. 完整事件链

| 阶段 | 结果 |
|---|---|
| inspect_eeg_bundle | success |
| Recording Review / Apply | success |
| recommend_analysis_config | success（首次调用因缺少 recording parent 被 Verifier 引导重试） |
| continuous preprocessing | success |
| fit_ica | success，250 Hz ICA 副本，32 EEG 通道，400/512 轮收敛 |
| ICA Review / Apply | success，IC2 被批准移除，生成 ICA clean |
| Epoch proposal / Apply | success，200/200 保留 |
| ERP | success，JSON/CSV/PNG |
| TFR | success，15 组 MAT/PNG，JSON 摘要 |
| behavior | success，JSON/CSV |
| Markdown report | success |
| claims artifact | success |
| report bundle | success |

Qwen 调用统计：Planner 18 次，Verifier 17 次，报告阶段 3 次模型调用；所有 `model.invoked` 记录均为 `qwen3.7-plus` / `openai_compatible`。中途 Qwen 曾提出未注册的 `tfr-analysis` skill，Verifier/Planner 随后改为直接调用已注册的 `analyze_tfr`，未影响最终结果。

## 4. ICA 结果

- MATLAB：R2018b；EEGLAB：2019.1。
- 方法：`pop_runica`，extended Infomax，rank 31，ICA 专用副本 250 Hz；非 EEG 辅助通道未进入 ICA。
- 网页实时进度从第 1 轮推进到第 400/512 轮并显示“已收敛”。
- 产物：`ica_fitted.set/.fdt`、`ica_clean.set/.fdt`、`ica_candidates.png`、IC02/IC07 review 图片、ICA 配置与结果 JSON。

## 5. ERP / TFR / behavior

- ERP：`erp_*_erp_result.json`、`erp_*_erp_components.csv`、conditions/differences/topographies PNG。结果为单被试探索性统计，不作群体推断。
- TFR：Fz/Pz/Oz × 条件 21–25 的 MAT/PNG，及 `tfr_analyze_result.json`；theta/alpha 参数来自 `sub03-ui` 配置。
- behavior：`behavior_*_behavior_result.json` 与 trials CSV。行为结果仅反映当前单被试和事件映射。

## 6. DatasetVersion 链

`recording (version_7b42a274...)`
→ `continuous (version_76fe39bb...)`
→ `ica_fitted (version_40243b934...)`
→ `ica_clean (version_56d969497...)`
→ `epoched (version_8ef657bf...)`

每个版本均绑定当前 Run、父版本和 SHA-256 Artifact 引用。

## 7. 本轮修复记录

1. BrainVision loader 与 `Stimulus/S` marker normalization，解决 epoch 空事件问题。
2. ICA 使用独立 250 Hz 副本并启用 ICLabel lite，降低长记录计算成本。
3. Review 批准候选为空时继承候选集合，保证 ICA clean 与批准方案一致。
4. 行为分析支持 epoched EEGLAB `.set`，避免 MNE 将 epochs 文件误读为 raw。
5. Qwen 报告阶段增加窄范围 deterministic bundle fallback：仅当三类分析均成功且报告技能已激活时，使用现有 epoched DatasetVersion 调用 `assemble_analysis_bundle`；不生成科学数值、不改变 Agent 架构。该 Run 中 Qwen 已正常生成报告计划，兜底未被触发。

## 8. 最终 Bundle 文件

最终 Run artifacts 已包含：`report.md`、`sub04_sub03-ui_analysis_report.md`、`report_bindings.json`、`manifest.json`、`provenance.json`、`dataset_versions.json`、ERP/TFR/ICA/behavior 全部产物。

## 9. 限制

这是单被试、单次真实网页验收。ERP/TFR/行为结果仅作流程与数据质量验证，不能替代预注册统计或多被试科研结论。
