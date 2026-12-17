# BINANCE — ENTER THE FUTURE V2 / THE FIRST BLOCK

Separate experimental asset path. V1 is unchanged. This is a 25-second original sci-fi commercial concept; the current milestone is a three-second, silent **motion proof of scene 03**, not the final commercial.

## Shot plan (25s)
| Time | Shot | Motion / story |
|---|---|---|
| 0–5 | The Divide | A lone builder holds a glowing cube overlooking a city separated by a vast chasm. |
| 5–9 | The First Block | Macro of the gloved hand seating the cube; a mechanical lock and gold signal. |
| 9–15 | The Chain Reaction | Steel bridge segments align and lock in sequence, camera accelerating over the newly formed bridge. |
| 15–21 | A Connected World | People approach each other from both sides; a rising aerial shows connected cities. |
| 21–25 | Brand Reveal | Golden lines resolve into the approved Binance logo and ENTER THE FUTURE. |

Voice-over: “The future doesn't arrive on its own.” / “We build it.” / “Together.”
Sound: atmospheric opening, silence before the mechanical click, rising impacts and original score, final brand hit. Finish and verify separately after approving the motion.

The visual keyframe is original AI-generated production art. Scene 03 purposely contains no people, text, or logos. This tests architectural motion before spending GPU time on character shots. The style uses graphite, cool haze and gold accents, not copied film assets.

## Kaggle: one-cell, first run

Download your V1 export before closing its active session. Create a separate notebook, enable GPU T4 and Internet. This proof uses Lightricks/LTX-Video-0.9.5 and CPU offload; T4 FP16 is experimental. Native resolution is 384x672, 16 fps (49 frames). The 576x1024, 24fps review export is a crop/upscale with frame repetition, not native 4K. No paid inference API. Downloads and weights need disk/RAM. Do not run concurrently with V1 on the same GPU. There is no verified timing estimate.

Paste this single cell in the fresh notebook (the branch is dedicated to V2):

```python
import sys, subprocess, urllib.request
from pathlib import Path
from IPython.display import Video, display, FileLink

root = Path("/kaggle/working/first-block-v2")
(root / "keyframes").mkdir(parents=True, exist_ok=True)
base = "https://raw.githubusercontent.com/superfual/OpenMontage/refs/heads/fual/first-block-v2/scripts/fual_cinema/v2/"
for name in ("first_block.py", "keyframes/scene_03.jpg"):
    urllib.request.urlretrieve(base + name, root / name)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "diffusers==0.35.2", "transformers>=4.48,<5", "accelerate>=1.0,<2",
    "sentencepiece", "protobuf", "imageio[ffmpeg]", "safetensors"])
subprocess.check_call([sys.executable, "-u", str(root / "first_block.py"), "--preset", "draft"])
out = Path("/kaggle/working/OpenMontage/projects/binance-first-block-v2/assets/video/scene_03_draft_review.mp4")
display(Video(str(out), embed=True))
display(FileLink(str(out)))
```

Wait for MODEL READY, the denoising progress bar, then RENDER SUCCESSFUL. A successful encode is not approval. Watch the clip: (1) bridge segments actually move and lock, (2) distinct shapes remain stable, (3) camera movement is smooth, (4) no flat/black frames, (5) gold energy travels down the bridge. If any fail, send the clip or error log; do not yet render the other scenes.

After shot approval, the same script supports --preset quality (6s, native 480x832, 97 frames, 35 steps). This will consume more compute; don't run it blindly. If Kaggle is out of memory or FP16 produces invalid outputs, report the error rather than restarting many times. The full I2V sequence, character reference, end card, voice and final assembly are later milestones.

Diffusers API: https://huggingface.co/docs/diffusers/api/pipelines/ltx_video
Model: https://huggingface.co/Lightricks/LTX-Video-0.9.5
Model license: https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.5.license.txt
