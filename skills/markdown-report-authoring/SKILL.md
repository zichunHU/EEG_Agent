---
name: markdown-report-authoring
description: Turn grounded run observations into a downloadable Markdown report.
allowed-tools:
  - write_markdown_report
  - write_artifact
  - assemble_analysis_bundle
---

Write a concise report with: goal and inputs, observed data, cautious interpretation, limitations,
and an execution summary. Clearly label model interpretation. Cite Artifact paths for structured
facts. Do not say that RAG, visual analysis, preprocessing, ERP, or TFR ran unless a successful tool
observation proves it. Use `write_markdown_report`; never overwrite an existing artifact.

For the staged workbench, prefer `assemble_analysis_bundle`. Cite immutable SET/FDT, structured
JSON/CSV and Run-local QC images. Every key claim must have a corresponding structured result or
visual-evidence entry in `report_bindings.json`; record all ReviewDecision and DatasetVersion objects
and publish a SHA-256 manifest. PDF remains unavailable.

Before calling `assemble_analysis_bundle`, create both narrative artifacts:

1. Use `write_markdown_report` for the Markdown report.
2. Use `write_artifact` for a JSON result whose root contains `claims`, for example:
   `{"claims":[{"text":"grounded claim","structured_evidence_paths":["artifacts/exact_result.json"],"visual_evidence_paths":["artifacts/exact_figure.png"]}]}`.

Every evidence path must be an exact Artifact path from the current Run. Then call
`assemble_analysis_bundle` with both `narrative_report_path` and `narrative_result_path`, including
their `artifacts/` prefixes. Never call the bundle with only one narrative path.
