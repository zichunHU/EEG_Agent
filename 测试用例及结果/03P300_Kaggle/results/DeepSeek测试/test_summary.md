# P300 Kaggle 双模型验收：DeepSeek-V4-Pro

## 测试结论

本次 Run 通过 EEG Agent 前端 Edge 页面完成，Run 已由数据库确认进入 `completed`。没有绕过网页创建分析结果；所有产物来自该 Run 的真实工具链。

- Run ID：`run_c3f2cfa2bd8c4c11999e75e8c924543c`
- 模型：`deepseek-v4-pro`
- Provider：`openai_compatible`
- Base URL：`https://api.deepseek.com`
- 范式：`p300-oddball`
- 数据：`P300S01_eeg_agent.set/.fdt`
- 总耗时：约 51 分 23 秒（3082.879 秒）
- Artifact：68
- DatasetVersion：5

## 完整执行链

上传 → Question Card（确认事件 1=standard、2=target，并忽略缺少的 10/11 反应事件）→ Recording Review/Apply → Continuous Review/Apply → ICA → ICA Review（批准移除 IC7）→ ICA Clean → Epoch Review/Apply（批准剔除 225 个异常 epoch，保留 3975）→ ERP → TFR → Behavior → Markdown report → claims → Bundle Assemble。

## 分阶段结果

| 阶段 | 结果 |
|---|---|
| inspect_eeg_bundle | 成功，8 通道、250 Hz、358372 点、4200 事件 |
| recommend_analysis_config | 成功，使用 p300-oddball 配置 |
| recording / continuous | 成功 |
| fit_ica | 成功，extended Infomax，317/512 轮，约 847 秒 |
| ICA Review / Apply | 成功，移除 IC7 |
| Epoch Review / Apply | 成功，剔除 225，保留 3975 |
| ERP | 成功，JSON/CSV/PNG 产物已生成；未自动检测到预定义成分峰值 |
| TFR | 成功，3–30 Hz，Fz/Cz/Pz，条件 1/2 的 MAT/PNG 已生成 |
| Behavior | 成功生成 JSON/CSV，但由于无 10/11 反应事件，正确率和 RT 不可计算 |
| Report Bundle | 成功，report、report_bindings、manifest、provenance、dataset_versions 已生成 |

## DeepSeek 调用记录

- Planner：16 次
- Verifier：16 次
- 报告作者阶段：4 次
- 所有 `model.invoked` 事件均记录为 `deepseek-v4-pro`。

## 与 Qwen 运行的差异

两次运行使用相同 P300 数据、范式和门禁流程，均完成 recording→continuous→ICA→epoch→ERP/TFR→behavior→Bundle。DeepSeek 本次 Run 的最终状态为 `completed`，且成功生成完整 Bundle；行为数据限制和缺失电极位置的科研限制与 Qwen 运行一致，不应据此夸大 ERP 或行为结论。

## 结果目录

- `artifacts/`：该 Run 的 68 个完整 Artifact
- `input_data/`：本次 SET/FDT 输入副本
- `report/`：最终 report、claims、manifest、provenance、dataset_versions、行为结果
- `run_result/run_summary.json`：机器可读运行摘要
