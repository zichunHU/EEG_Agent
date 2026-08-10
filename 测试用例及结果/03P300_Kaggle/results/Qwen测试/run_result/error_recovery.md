# 终止性 Verification 错误与恢复记录

- Run ID: `run_c447875052e8493492f1184d11e12a5f`
- 首次错误阶段: final Verification（发生在 `assemble_analysis_bundle` 成功之后）
- 异常: `ModelClientError: Model failed to return valid VerificationDecision after 3 attempts`
- 当时状态: `failed`, `turn_count=20`
- 已确认的事实: `assemble_analysis_bundle` 已成功写入 report.md、report_bindings.json、manifest.json、provenance.json、dataset_versions.json；ERP、TFR、Behavior 结果均已存在。
- 恢复方式: 后端只在最后一个工具步骤为成功的 `assemble_analysis_bundle` 且 completion gates 无缺口时，写入确定性 `VerificationDecision(status=complete)`，追加 `verification.completed`，并将同一 Run 设置为 `completed`。
- 未执行: 没有重跑 preprocessing、ICA、Epoch、ERP、TFR、Behavior 或 Report；没有新建 Run；没有修改数据库内容来伪造结果。
