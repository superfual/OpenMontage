"""THE FIRST BLOCK — standalone I2V shot approval gate for OpenMontage.
Run on a fresh Kaggle GPU notebook. Never touches the V1 project or publishes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

MODEL = "Lightricks/LTX-Video-0.9.5"
KEYFRAME_SHA256 = "f93b8034cb04da6d8cd15872009a6164080f7d1465dd1afd9af1bba17e060d60"
PROJECT = Path("/kaggle/working/OpenMontage/projects/binance-first-block-v2")
PRESETS = {
    "draft": dict(width=384, height=672, num_frames=49, fps=16, steps=20, duration=3),
    "quality": dict(width=480, height=832, num_frames=97, fps=16, steps=35, duration=6),
}
PROMPT = (
    "A photorealistic cinematic tracking shot down a vast unfinished steel bridge over a "
    "misty abyss. The nearest massive graphite bridge segment rotates flat and locks "
    "into the platform with mechanical precision. Successive floating rectangular "
    "segments draw together and lock edge to edge in a rapid sequential chain reaction "
    "toward the distant city. A thin amber-gold light races along the joining seams. "
    "The camera pushes forward low above the newly joined deck, accelerating smoothly. "
    "The fixed distant skyline stays coherent; drifting atmospheric fog, subtle metal "
    "dust, realistic reflections, deep slate and black contrasted with warm gold. "
    "One continuous take, solid massive architecture, no scene cuts."
)
NEGATIVE = (
    "flicker, morphing buildings, liquid metal, melting blocks, wobble, duplicated objects, "
    "jittery camera, warped perspective, explosion, neon signs, illustration, game graphics, "
    "text, watermark, logos, people"
)

def run(*args):
    return subprocess.run([str(x) for x in args], check=True)

def probe(path):
    data = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                    "-show_format", "-of", "json", str(path)], text=True)
    return json.loads(data)

def check_video(path, width, height, fps, duration):
    info = probe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (width, height), "Unexpected output dimensions"
    assert v["r_frame_rate"] == f"{fps}/1", "Unexpected frame rate"
    assert abs(float(info["format"]["duration"]) - duration) < 0.12, "Unexpected duration"
    run("ffmpeg", "-v", "error", "-i", path, "-f", "null", "-")
    return info

def keyframe(path):
    from PIL import Image
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != KEYFRAME_SHA256:
        raise ValueError("Keyframe checksum failed. Download the supplied scene_03.jpg again.")
    with Image.open(path) as im:
        return im.convert("RGB")

def prepare_image(path, width, height):
    from PIL import Image, ImageOps
    return ImageOps.fit(keyframe(path), (width, height), method=Image.Resampling.LANCZOS)

def encode_preview(native, target, duration):
    """Portrait review export. Native diffusion frames are retained separately."""
    part = target.with_name(target.stem + ".partial.mp4")
    run("ffmpeg", "-v", "error", "-y", "-i", native, "-an", "-vf",
        "scale=576:1024:force_original_aspect_ratio=increase:flags=lanczos,"
        "crop=576:1024,setsar=1,fps=24",
        "-t", duration, "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", part)
    check_video(part, 576, 1024, 24, duration)
    os.replace(part, target)

def render(image_path, preset="draft", seed=20261218, project=PROJECT, overwrite=False):
    # Heavy imports happen only when a render is explicitly requested.
    import torch
    import numpy as np
    from diffusers import LTXImageToVideoPipeline
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Enable a Kaggle GPU accelerator; no CPU fallback.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg/ffprobe not installed.")
    spec = PRESETS[preset]
    project = Path(project)
    out = project / "assets" / "video"
    out.mkdir(parents=True, exist_ok=True)
    native = out / f"scene_03_{preset}_native.mp4"
    native_part = native.with_name(native.stem + ".partial.mp4")
    target = out / f"scene_03_{preset}_review.mp4"
    meta_path = target.with_suffix(".json")
    if target.exists() and not overwrite:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if (meta.get("seed"), meta.get("keyframe_sha256"), meta.get("preset")) == (seed, KEYFRAME_SHA256, preset):
                check_video(target, 576, 1024, 24, spec["duration"])
                print(f"EXISTING VERIFIED REVIEW: {target}", flush=True)
                return target
        raise FileExistsError(f"{target} exists; use --overwrite only for an intentional rerender.")
    image = prepare_image(image_path, spec["width"], spec["height"])
    print("KEYFRAME VERIFIED |", image.size, flush=True)
    free, total = torch.cuda.mem_get_info(0)
    if free / 2**30 < 11:
        raise RuntimeError("Less than 11 GiB GPU memory free. Use a fresh session; save V1 outputs first.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | {free/2**30:.1f}/{total/2**30:.1f} GiB free", flush=True)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print(f"MODEL: {MODEL} | dtype={dtype} | CPU offload | no paid inference API", flush=True)
    print("First run downloads model weights; progress is separate from generation.", flush=True)
    t0 = time.monotonic()
    pipe = LTXImageToVideoPipeline.from_pretrained(MODEL, torch_dtype=dtype, low_cpu_mem_usage=True)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    print(f"MODEL READY | {preset} | {spec['num_frames']} frames | {spec['steps']} steps", flush=True)
    try:
        with torch.inference_mode():
            frames = pipe(
                image=image, prompt=PROMPT, negative_prompt=NEGATIVE,
                width=spec["width"], height=spec["height"], num_frames=spec["num_frames"],
                frame_rate=spec["fps"], num_inference_steps=spec["steps"],
                guidance_scale=3.0, decode_timestep=0.05, decode_noise_scale=0.025,
                # LTX adds decode noise with torch.randn on the execution device.
                generator=torch.Generator(device="cuda:0").manual_seed(seed),
                output_type="pil",
            ).frames[0]
        if len(frames) < spec["duration"] * spec["fps"]:
            raise RuntimeError("Model returned too few frames.")
        sampled = [np.asarray(frames[i], dtype=np.float32) for i in (0, len(frames)//2, len(frames)-1)]
        if any(not np.isfinite(a).all() or a.std() < 2 for a in sampled):
            raise RuntimeError("Flat/invalid frames detected; FP16 compatibility may be the cause. Do not upscale.")
        print("DENOISING COMPLETE | exporting native video", flush=True)
        export_to_video(frames, str(native_part), fps=spec["fps"])
        os.replace(native_part, native)
        encode_preview(native, target, spec["duration"])
        del frames
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError("GPU out of memory. Stop and report this; do not automatically rerender.") from e
    finally:
        del pipe
        torch.cuda.empty_cache()
    meta = dict(scene="03", title="The Chain Reaction", status="awaiting_visual_review",
                preset=preset, seed=seed, model=MODEL, mode="image-to-video",
                gpu=torch.cuda.get_device_name(0), dtype=str(dtype), keyframe_sha256=KEYFRAME_SHA256,
                render_seconds=round(time.monotonic()-t0, 1), spec=spec,
                native=str(native), review=str(target), prompt=PROMPT, negative_prompt=NEGATIVE,
                review_resolution=[576, 1024], review_fps=24,
                notes="Silent motion proof only; 24 fps repeats native 16 fps frames. Not a final cut.")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"RENDER SUCCESSFUL: {target}", flush=True)
    print("AWAITING VISUAL REVIEW — do not render the remaining scenes yet.", flush=True)
    return target

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, default=Path(__file__).parent/"keyframes"/"scene_03.jpg")
    p.add_argument("--preset", choices=PRESETS, default="draft")
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--project", type=Path, default=PROJECT)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--check-keyframe", action="store_true")
    a = p.parse_args()
    if a.check_keyframe:
        print("KEYFRAME OK:", keyframe(a.image).size)
        return
    render(a.image, a.preset, a.seed, a.project, a.overwrite)

if __name__ == "__main__":
    main()
