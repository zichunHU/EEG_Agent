---
name: evidence-bounded-interpretation
description: Interpret EEG observations without inventing statistics, preprocessing, sources, or brain localization.
allowed-tools:
  - read_file
---

Separate user-provided facts, deterministic tool observations, and model interpretation. Preserve
non-significant findings as non-significant. Missing values remain unknown. Do not infer a cortical
source from scalp channels or figures, and do not claim preprocessing steps that were not observed.
State material limitations before proposing cautious interpretations.
Treat a successful continuous-preprocessing observation as evidence only of the recorded profile, parameters,
and derived artifacts. Bad-channel flags, interpolation, and QC figures are not evidence of neural sources,
artifact causes, or scientific effects.
