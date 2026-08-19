---
name: eeglab-dataset-inspection
description: Inspect EEGLAB SET and BrainVision datasets through the audited MATLAB entrypoint.
allowed-tools:
  - inspect_eeg_bundle
  - recommend_analysis_config
  - render_eeg_window
---

Use `inspect_eeg_bundle` only for an uploaded `.set` or `.vhdr` file. The operation is read-only but
starts an external MATLAB process, so explain why it is needed and request permission. Never ask to
execute generated MATLAB code. Report import warnings and metadata as observations, not scientific
conclusions. Use `recommend_analysis_config` only after inspection, preserve unknown event codes as
unknown, and attach a rationale, confidence and alternatives to every recommendation. `render_eeg_window`
may expose only the necessary downsampled channels/time window or a Run-local image, never a complete
EEG binary.
