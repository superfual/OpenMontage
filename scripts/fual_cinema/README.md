# Enter the Future — Kaggle asset bridge

Format: original 25-second vertical sci-fi brand commercial, inspired by broad
cinematic techniques (symmetry, geometric architecture, low-key black/gold
lighting). Not an imitation of specific characters, costumes, or film frames.

This is a small **external asset-preparation helper** for the OpenMontage
cinematic pipeline, not a replacement pipeline, checkpoint writer, or publisher.
It keeps the upstream code untouched.

## 1. Render source clips (Kaggle, existing notebook)

Use the existing successfully loaded `pipe` (Wan 2.1 T2V 1.3B). Do not reinstall
or reload it if it is already present. Import this file in a new cell; follow the
instructions in the chat for downloading it from the branch.

```python
from enter_future import render_scene, status
from IPython.display import Video, display
p = render_scene("01", pipe)
display(Video(str(p), embed=True))
```

Watch each clip before committing the next scene. Repeat with IDs `02`, `03`,
`04`. Each render writes a native 16 fps MP4 and a JSON sidecar and passes
ffprobe. Existing valid files are skipped unless explicitly overwritten.
Do not reset the notebook; persist/download the assets before the session ends.
Different prompts can produce different faces despite identical seed/wardrobe.
This is text-to-video, not image-to-video or true Character Lock; use shadowed
faces and rear angles. No paid API is used. GPU quota and runtime are finite.

## 2. Create the ending and original sound bed

```python
from enter_future import brand_card, sound_bed
brand_card()   # or brand_card(logo_png="/kaggle/working/official_logo.png")
sound_bed()
```

The default geometric symbol is approximate; use an approved transparent Binance
logo asset for publication. Audio is a generated synthetic design bed, not a
licensed film soundtrack.

## 3. Review edit (optional external proof, after visual approval)

```python
from enter_future import review_cut
p = review_cut(approved=True)  # music-only preview; explicitly not the voiced final
display(Video(str(p), embed=True))
```

For narration, produce 3 separate voice recordings (Piper or human voice), then
provide them to `review_cut(approved=True, voice_paths=[path1,path2,path3])`.
Script:
- 0.65s: Every future begins with a choice.
- 10.35s: A world without boundaries.
- 15.35s: Don't wait for the future. Build it.

The output is 25 seconds, exact 1080x1920, 24 fps H.264/AAC. The 480x832 native
AI footage is center-cropped and upscaled; 16-to-24fps conversion repeats frames,
not true native 24fps. The review cut never substitutes stills or automatically
reuses the separate first test clip.

## 4. OpenMontage production handoff

Copy the project folder `binance-enter-the-future` under the OpenMontage
checkout's `projects/` folder (the Kaggle helper already uses this layout).
The files under assets/ are source assets for the selected cinematic pipeline.
The external review cut is not an OpenMontage workflow completion. Follow
`AGENT_GUIDE.md` and `pipeline_defs/cinematic.yaml`: registry preflight,
proposal and runtime approval, script, scene plan, asset review, edit, compose
and publish. Keep the approved sources and sidecars, and explicitly review
visual continuity, pronunciation, pacing, proper logo and rights before posting.
Do not treat this helper's sidecars as native OpenMontage canonical checkpoints.
