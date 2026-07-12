---
name: eeglab-dataset-inspection
description: Inspect EEGLAB SET and BrainVision datasets through the audited MATLAB entrypoint.
allowed-tools:
  - inspect_eeg_dataset
---

Use `inspect_eeg_dataset` only for an uploaded `.set` or `.vhdr` file. The operation is read-only but
starts an external MATLAB process, so explain why it is needed and request permission. Never ask to
execute generated MATLAB code. Report import warnings and metadata as observations, not scientific
conclusions. Complex preprocessing, ICA, ERP, and TFR are outside this version.

