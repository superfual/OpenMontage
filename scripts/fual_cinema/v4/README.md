# THE FIRST BLOCK — V4 production candidate

Continue in the **same Kaggle GPU T4 session** to reuse the downloaded LTX model and installed packages. V4 re-renders only the four short non-approved scenes, keeping the exact user-approved three-second bridge source and the V3 orchestral edit. All four scenes are image-to-video, with constrained camera and movement. The 18-second output has five I2V story shots plus a designed brand end card. Native new shots are 384×672, 16fps, 20 denoising steps. Export is upscaled to 1080×1920 at 24fps; not native 4K. No generated voice or synthetic sound.

Run `python scripts/fual_cinema/v4/production.py` from the repo with Python, PyTorch CUDA, diffusers 0.35.2, transformers 4.x, accelerate, sentencepiece, protobuf, Pillow, imageio/ffmpeg. On Kaggle the script creates `/kaggle/working/first-block-v4-output/THE_FIRST_BLOCK_V4_SUBMISSION_CANDIDATE.mp4` and retains each new native shot and signature; re-running resumes compatible verified shots. `--assemble-only` edits approved existing checkpoints without GPU. `--check-assets` verifies all hashes before model loading. No fallback stills, automatic posting, or claim of visual quality approval. Review the finished cut and rerender individually only if needed.

Timeline: 0–3s the divide; 3–4.875s the first block; 4.875–7.875s exact approved chain reaction; 7.875–10.875s the network; 10.875–14.542s community; 14.542–18s brand reveal.

## Credits and asset handling

- `scene_03_approved.mp4`: exact user-approved original I2V shot; created for this project.
- `titan_18s.m4a`: audio excerpt from the V3 editorial review, derived from composer Scott Buckley's **Titan**, CC BY 4.0. Trimmed to 18s, level-adjusted and faded. Do not omit attribution. Source: https://www.scottbuckley.com.au/library/titan/ ; license: https://creativecommons.org/licenses/by/4.0/ . Credit in published description: 'Titan' by Scott Buckley – released under CC-BY 4.0. www.scottbuckley.com.au. Excerpt trimmed and faded. Verify contest rules before posting.
- `binance-symbol.png`: transparent emblem sourced from https://commons.wikimedia.org/wiki/File:Binance_Logo.svg (derived mark; Commons lists public-domain geometry, trademark rights remain). Check against https://design.binance.vision/882e92a34/p/001e0b-binance-style-guide before submission. Unofficial contest film; no affiliation claim.

All assets are included so Kaggle does not need to fetch a score or bridge clip from another site or regenerate the approved scene. V2 and V3 files are unaffected.
