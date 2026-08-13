# P300 Kaggle Qwen 网页验收结果

- Run ID: `run_c447875052e8493492f1184d11e12a5f`
- 状态: `completed`
- 模型: `qwen3.7-plus`
- Provider: `openai_compatible`
- 数据: `P300S01_eeg_agent.set` + `P300S01_eeg_agent.fdt`
- 范式: `p300-oddball`
- 数据参数: 8 通道，250 Hz，358372 samples，约 1433.488 s，4200 events
- Run 时间（UTC）: 2026-08-08 18:05:59 至 2026-08-09 03:39:14（包含网页审批等待）

## 流程状态

| 阶段 | 结果 | 备注 |
|---|---|---|
| Upload / Run 创建 | success | 真实 Edge UI 上传 SET/FDT |
| Planner / Verifier | success | 后续调用均记录为 qwen3.7-plus |
| inspect_eeg_bundle | success | SET/FDT 解析成功，事件为 1/2 |
| Recording review / apply | success | recording DatasetVersion 已生成 |
| Continuous preprocessing | success | 0.1–30 Hz，ICA band 1–30 Hz |
| ICA fit | success | `runica`, extended Infomax，8 components，收敛 318/512，约 10m39s |
| ICA review / clean | success | ICA 候选 IC7，网页审核批准并生成 ica_clean |
| Epoch review / apply | success | 4200 epochs 保留，移除 0 |
| ERP | success | standard 4196，target 2338；生成 JSON/CSV/PNG |
| TFR | success | Fz/Cz/Pz、条件 1/2、theta/alpha/beta；生成 MAT/PNG/JSON |
| Behavior | success | 33 trials；因缺少有效 response 事件未计算 accuracy/RT |
| Report / Bundle | success | report.md、bindings、manifest、provenance、dataset_versions 均存在 |

## DatasetVersion 链

`recording` → `continuous` → `ica_fitted` → `ica_clean` → `epoched`

- `version_e2d55a15392e4dbf90fa0adf1aab9576`
- `version_c7342c60e10a4822b4cfb17088996060`
- `version_9796f7ca77e6463891db4a63fcf9bb97`
- `version_b8bb2ad5699e4e1a9999a554840ae6b0`
- `version_76e1acbeb4954e9aa3fb1bd1b3d065b9`

## 模型调用与恢复

数据库记录：planner 15 次、report_authoring 7 次、verifier 15 次。ERP/TFR/行为及最终 Bundle 均已成功完成。第一次终止性 Verification 因 Qwen 返回无效 JSON 而失败；在不重跑分析的前提下，后端通过“最后一步 assemble_analysis_bundle 成功 + completion gates 无缺口”的确定性门禁恢复为 completed，并记录 `verification.completed` 与 `run.status_changed` 事件。

## 结果位置

- 完整 Artifact 备份: `artifacts/`
- 报告 Bundle: `report/`
- 输入文件: `input_data/`
- Run 数据库与事件摘要: `run_result/`

Artifact 数量：68；DatasetVersion 数量：5。

> 本目录只记录本次 Qwen Run。DeepSeek Run 未在本次续接操作中创建或伪造。
