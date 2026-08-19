---
name: markdown-report-authoring
description: Turn grounded run observations and traceable literature evidence into a downloadable Markdown report.
allowed-tools:
  - write_markdown_report
  - write_artifact
  - assemble_analysis_bundle
---

Write a concise report with: goal and inputs, observed data, cautious interpretation, limitations,
literature evidence when actually retrieved, and an execution summary. Clearly label model
interpretation. Cite exact Artifact paths for structured facts. Do not say that RAG, visual analysis,
preprocessing, ERP, or TFR ran unless a successful tool observation proves it. Use
`write_markdown_report`; never overwrite an existing artifact.

When the Run uses `evidence_mode=required`, do not author the final report until a successful
`rag_retrieve` observation exists. The report must contain exactly one `文献证据与专业解释` section.
That section must separate (a) current-Run observed EEG facts from (b) literature background and
(c) cautious model interpretation. Literature must never be used to turn a non-significant
current-Run result into a significant or mechanistic finding.

For RAG-backed claims, cite only `citation_id` values present in the current Run's successful
`rag_retrieve` or `verify_claim` observation and bind each claim to the exact
`artifacts/rag_evidence_*.json` or `artifacts/rag_claim_check_*.json` path. A partial/not-ready bundle,
condition mismatch, incomplete citation, warning, contradiction, or weak aspect coverage must be
reported as a limitation rather than silently converted into a confident conclusion.

For the staged workbench, prefer `assemble_analysis_bundle`. Cite immutable SET/FDT, structured
JSON/CSV, Run-local QC images, and RAG evidence artifacts. Every key claim must have corresponding
evidence in `report_bindings.json`; record all ReviewDecision and DatasetVersion objects and publish
a SHA-256 manifest. PDF remains unavailable.

Before calling `assemble_analysis_bundle`, create both narrative artifacts:

1. Use `write_markdown_report` for the Markdown report.
2. Use `write_artifact` for a JSON result whose root contains `claims`, for example:
   `{"claims":[{"text":"grounded claim","structured_evidence_paths":["artifacts/exact_result.json"],"visual_evidence_paths":["artifacts/exact_figure.png"],"literature_evidence_paths":["artifacts/rag_evidence_step_001.json"],"citation_ids":["cit_001"]}]}`.

Every evidence path must be an exact Artifact path from the current Run. Citation IDs must exist in
the referenced RAG artifacts. Then call `assemble_analysis_bundle` with both
`narrative_report_path` and `narrative_result_path`, including their `artifacts/` prefixes. Never call
the bundle with only one narrative path.
