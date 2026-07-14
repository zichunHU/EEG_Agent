# MATLAB skill-engineering sources

This project does not install or vendor the MathWorks MATLAB Agentic Toolkit. The controlled
`eeglab-continuous-preprocessing` Skill adapts only its engineering ideas: progressive disclosure,
up-front failure guidance, explicit executable boundaries, and testable contracts.

- MathWorks, [MATLAB Agentic Toolkit](https://github.com/matlab/matlab-agentic-toolkit), consulted
  2026-07-14.
- MathWorks, [How to engineer an AI skill for MATLAB](https://blogs.mathworks.com/matlab/2026/05/11/how-to-engineer-an-ai-skill-for-matlab/),
  consulted 2026-07-14.
- EEGLAB, [Clean Rawdata plugin](https://eeglab.org/plugins/clean_rawdata/), consulted 2026-07-14.
- EEGLAB, [FIR filter FAQ](https://eeglab.org/others/Firfilt_FAQ.html), consulted 2026-07-14.

The repository-owned MATLAB entrypoint and its tests are the authoritative implementation. The linked
sources inform design decisions but do not expand the profile's explicit permission boundary.
