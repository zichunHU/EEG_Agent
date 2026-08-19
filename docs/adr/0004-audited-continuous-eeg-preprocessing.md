# Superseded: permit one audited continuous EEG preprocessing profile

Status: Superseded by `0004-staged-eeg-workbench.md`.

The harness extends its prior read-only MATLAB boundary with exactly one project-owned preprocessing
entrypoint: `continuous-qc-v1`. It runs only after a successful inspection of the same upload and a
fresh user confirmation, accepts only a Python-written validated JSON configuration, and produces a
new immutable Run Artifact version rather than changing the upload. The entrypoint requires complete
channel locations, Clean Rawdata 2.91+, FIRfilt and Signal Processing Toolbox; it permits filtering,
automatic bad-channel removal, spherical interpolation and rereferencing only. ASR, time-window
rejection, ICA, epoching, ERP and time-frequency analysis remain outside this permission boundary.
Outputs are staged, allow-listed, hashed and published without overwrite; the source data package is
hashed before and after execution. This adds a useful, reviewable workflow without granting arbitrary
MATLAB execution or silently turning QC observations into scientific claims.
