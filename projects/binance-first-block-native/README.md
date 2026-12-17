# THE FIRST BLOCK — native OpenMontage production
This is the original 30s script, not a new V5 custom renderer. Canonical project follows `pipeline_defs/cinematic.yaml` and the native checkpoint protocol.

Status: research completed; proposal awaits user provider/runtime approval. Preflight was run in a CPU workspace, not on the user's Kaggle GPU. No video generation provider configured in that workspace (0/36). Actual generation is blocked. No paid API call authorized. No still-led fallback. HyperFrames is discoverable; Remotion dependencies are not installed in the audited workspace. Do not claim these are Kaggle results.

Resume from repo root using the repo's agent, `lib.checkpoint.get_next_stage`, native `tools.tool_registry`, and the individual stage directors. Do not skip checkpoints. Review actual generated motion for the hero "cube seats / bridge locks" sample before a batch. Source reference keyframes, approved bridge shot and score excerpt are available under `scripts/fual_cinema/v2/keyframes` and `scripts/fual_cinema/v4/assets`. They are references, not a substitute for new footage. See proposal for credits and 30-second music selection caveat.

Git-tracked checkpoint seed is intentional so the user's Kaggle checkout can resume across sessions; generated assets and renders remain ignored. No changes to the pipeline or core tool implementations.
