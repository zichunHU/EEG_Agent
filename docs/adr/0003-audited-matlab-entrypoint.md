# Permit MATLAB only through an audited project entrypoint

The Agent may inspect EEG data with MATLAB and EEGLAB, but it cannot generate arbitrary MATLAB code. Python invokes one fixed project-owned batch entrypoint, supplies paths through environment variables, confines files to the Run workspace, and requires user confirmation. This trades some flexibility for a reviewable and injection-resistant scientific-tool boundary.

