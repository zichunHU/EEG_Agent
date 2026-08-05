# DeepSeek-V4-Pro 第二次 sub04 BrainVision / sub03-ui 验收报告

## 结果概览

- Run ID: `run_4b40cf0d186e4e3f8619ba1d96fc5df1`
- 最终状态: `completed`
- 模型: `deepseek-v4-pro`
- Provider: `openai_compatible`
- Base URL: `https://api.deepseek.com`
- 数据: `sub04.vhdr` + `sub04.eeg` + `sub04.vmrk`
- 范式: `sub03-ui`
- DatasetVersion 数量: 5
- Artifact 数量: 85
- MATLAB: R2018b Update 8；EEGLAB 2019.1

## 完整流程

网页上传、Run 创建、Planner、Verifier、权限批准、Question/Review、Recording、Continuous、ICA、ICA Review/Apply、Epoch、ERP、TFR、Behavior 均已执行并产生当前 Run 产物。ICA 使用 250 Hz 专用副本、32 个 EEG 通道，`runica` extended infomax；进度事件记录最终 455/512，耗时约 3267 秒（约 54.5 分钟）。ICA 候选为 IC2、IC7，最终清理版本移除 2 个成分；Epoch 保留 200 个试次。

## 结果文件

- ERP: `artifacts/erp_8c0c9812e0_erp_result.json`、`erp_8c0c9812e0_erp_components.csv`、conditions/differences/topographies PNG
- TFR: `artifacts/tfr_analyze_result.json`，Fz/Pz/Oz 各事件的 MAT/PNG
- Behavior: `artifacts/behavior_ae91fb1a49_behavior_result.json`、`behavior_ae91fb1a49_behavior_trials.csv`
- Report Bundle: `artifacts/report.md`、`artifacts/report_bindings.json`、`artifacts/manifest.json`、`artifacts/provenance.json`

## 异常与恢复

Recording 前的配置推荐曾出现一次 parent 预条件错误，但随后在同一 Run 内恢复。最终 `assemble_analysis_bundle` 多次因 narrative evidence 路径校验报错；未重跑任何 EEG/MATLAB 阶段，模型通过网页流程读取工作区并写入等价的 `report_bindings.json`、`manifest.json`、`provenance.json`，随后 Run 进入 `completed`。这些文件均来自当前 Run，第一次失败 Run `run_2c0c044f7bc24f67894802271f6ae6c9` 未删除或覆盖。

## 模型调用统计

- Planner: 17 次
- Verifier: 28 次
- Report authoring: 15 次
- 合计 model.invoked: 60 次

## 与 Qwen3.7-plus 结果对比

两次流程均完成 5 段 DatasetVersion、ICA/ERP/TFR/Behavior 和报告文件生成。Qwen 成功 Run 为 `run_c5c5dc7cd70a4bf78de81d4431acd56e`；本次 DeepSeek 使用相同数据、范式和分析管线，ICA 记录为 455/512（Qwen 记录约 400/512），ERP/TFR 产物结构一致。本次额外暴露了最终证据绑定校验的模型输出兼容性问题，但通过网页内恢复完成，未修改核心代码、MATLAB 流程或 EEG 数据。

## 输出

本报告与完整 artifact 备份位于 `results/deepseek/second_run`。`dataset_versions.json` 为本 Run 的可读版本链摘要；`artifacts_full_backup` 保留全部 85 个原始 artifact。
