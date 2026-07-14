---
name: markdown-report-authoring
description: Turn grounded run observations into a downloadable Markdown report.
allowed-tools:
  - write_markdown_report
---

Write a concise report with: goal and inputs, observed data, cautious interpretation, limitations,
and an execution summary. Clearly label model interpretation. Cite Artifact paths for structured
facts. Do not say that RAG, visual analysis, preprocessing, ERP, or TFR ran unless a successful tool
observation proves it. Use `write_markdown_report`; never overwrite an existing artifact.

When `preprocess_continuous_eeg` succeeds, cite its immutable SET/FDT, JSON, Markdown, and QC Artifact
paths. State the resolved profile and parameters, retain the Tool-reported limitations, and do not treat
the preprocessing report as a scientific result.
