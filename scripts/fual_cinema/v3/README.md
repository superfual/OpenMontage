# FIRST BLOCK V3 — editorial review, no GPU

Purpose: improve edit, music, camera pacing and avoid V2's unpredictable object morphing / synthetic voice and score. The 18s cut is a hybrid of controlled 2D camera crops on the V2 keyframes and the **already approved 3s scene 03** motion clip. It is not a fully animated film, or a final publish approval. No GPU or paid inference API is needed. Do not overwrite V2.

- 0–3s: approach the divide
- 3–4.875s: cube close-up
- 4.875–7.875s: approved bridge motion
- 7.875–10.875s: connected city, controlled pullback
- 10.875–14.542s: community, controlled push
- 14.542–18s: clean Binance brand text (or supplied official symbol)

Install FFmpeg/FFprobe and Pillow. Run:
```
python editorial_cut.py --keyframes ../v2/keyframes --motion /path/to/scene_03_draft_review.mp4 --output THE_FIRST_BLOCK_V3_EDITORIAL_REVIEW.mp4
```

Script automatically downloads the original orchestral score (or pass --music /path/to/sb_titan.mp3). The edit uses a timed excerpt with level adjustment and fades. No generated voice or synthesized SFX. For further shot-by-shot improvement, pass --replace 02=/path/to/approved_scene_02.mp4 (only individually approved clips), and likewise IDs 01,04,05. The source must be at least the slot duration. Optionally pass --logo /path/to/approved_official_symbol.png. Default brand wordmark is typography, not official artwork. Native source resolution is lower than 1080x1920; the export is upscaled.

Music credit for any published cut, in post description:
'Titan' by Scott Buckley - released under CC-BY 4.0. www.scottbuckley.com.au. Excerpt trimmed and faded.
Source: https://www.scottbuckley.com.au/library/titan/
License: https://creativecommons.org/licenses/by/4.0/
Confirm the contest allows third-party licensed music and proper attribution before submission.
