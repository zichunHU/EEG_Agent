# Qwen sub03 EEG analysis bundle

This directory publishes the source data and complete immutable artifacts for:

- Run: `run_3e16616e62bd4cce8f07533b94bc753a`
- Model: `qwen3.6-plus`
- Run status: `completed`
- Analysis date: 2026-07-26

## Archives

| Archive | Contents | SHA-256 |
| --- | --- | --- |
| `qwen-sub03-original-brainvision.tar.gz` | The two original BrainVision recordings (`.vhdr`, `.vmrk`, `.eeg`), six files total | `5b606edb077f27fd01fb9eea82e09d1fc7e9d9d7c16f2eac54f772a0300ce2a7` |
| `qwen-sub03-run_3e16616e-results.tar.gz` | All 101 immutable Run artifacts: reports, provenance, review decisions, SET/FDT datasets, ERP, TFR, ICA, behavior, CSV/JSON, and PNG results | `75fc87dac70bad1690bd1eb57cff80c66501c703c44e0e39374fc4accede7056` |

The archives are stored through Git LFS because several EEG/FDT files exceed
GitHub's normal per-file limit.

## Security boundary

The upload deliberately excludes `.data/model-profiles.json`, `.env`, API keys,
the SQLite database, caches, and staging directories. Before packaging, all 107
included files were checked against locally saved API key values and common
credential patterns; no matches were found.

## Verification

```bash
shasum -a 256 qwen-sub03-*.tar.gz
tar -tzf qwen-sub03-original-brainvision.tar.gz
tar -tzf qwen-sub03-run_3e16616e-results.tar.gz
```
