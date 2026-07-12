# Separate progressively disclosed project Skills from executable Tools

Web Agent Skills live only under the repository `skills/` directory and expose metadata until the model explicitly activates them. Skills provide trusted guidance but never grant permission or execute code; side effects remain in schema-validated Tools. This preserves Claude Code's useful progressive-disclosure pattern without reading or polluting global Skill installations.

