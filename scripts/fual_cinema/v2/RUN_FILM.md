# THE FIRST BLOCK — 30-second production run

Original cinematic storyline, separate from V1. Scene 03 is the exact keyframe of the approved motion proof. The four new keyframes share the same graphite city, gold seam and builder. All generated clips require visual review; this is not an official Binance advertisement.

| Time | Shot | Sound / voice-over |
|---|---|---|
| 00–05 | The Divide: the builder faces the chasm | "Every future begins with a choice." |
| 05–10 | The First Block: cube seated in a socket | "One block."; metallic lock |
| 10–16 | The Chain Reaction: floating slabs align | Escalating percussive mechanical impacts |
| 16–22 | The Network Awakens: aerial reveals connected cities | "A world without boundaries."; rising harmonic score |
| 22–26 | Together: the builder and people cross | "Don't wait for the future. Build it." |
| 26–30 | Brand Reveal | Particle reveal and bass hit |

## Kaggle
Use the existing V2 GPU T4 notebook with Internet enabled. Do not end the active session if it has outputs you want to keep. Paste a NEW code cell after the successful proof. The cell downloads the files at the published commit, uses the same tested Diffusers 0.35.2 LTX pipeline and CUDA generator, creates all five I2V scenes in one process and assembles 30s. Standard retains the tested 384x672 source resolution, 16fps and 20 diffusion steps; 5–6s clips are longer than the 3s proof and are not yet GPU-tested. Quality grows to 480x832 and 30 steps; do not choose it until standard works. Output is 1080x1920 24fps (upscale and repeated frames, NOT native 4K).

Optional local TTS: Piper and the LJSpeech voice (public-domain training data); if unavailable, the file name explicitly says music_only_review. The original score and sound effects are synthesized offline, not copied movie music. If narration fails, install the dependency and run again with --assemble-only, which verifies and reuses all existing checkpoints without GPU rendering. Use --logo with a transparent official symbol PNG if available. Without one, the card is a geometric approximation and should be checked against the official brand artwork before posting.

Checkpoints are stored under assets/video/standard; rerunning the same script in that Kaggle session reuses verified shots. Kaggle session reset can erase local files; download completed video/checkpoints before stopping. A GPU OOM stops at the failed scene, rather than silently changing the render settings. If only audio/brand needs changing, use --assemble-only. The --animatic mode is static CPU testing only, never a generated motion cut.

Sources:
- https://huggingface.co/Lightricks/LTX-Video-0.9.5
- https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.5.license.txt
- https://github.com/OHF-Voice/piper1-gpl
- https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/en/en_US/ljspeech/medium/MODEL_CARD
- https://www.binance.com/en-GB/press (official style guide)
