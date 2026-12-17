"""Kaggle asset bridge for BINANCE — ENTER THE FUTURE.

An external, no-paid-API asset supplier for OpenMontage's cinematic pipeline.
Import it into the already-loaded Wan notebook. It does not advance any
OpenMontage checkpoint, replace its registry, or publish anything.
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
PROJECT_ID = "binance-enter-the-future"
KAGGLE_PROJECT = Path("/kaggle/working/OpenMontage/projects") / PROJECT_ID
FPS = 16
FINAL_FPS = 24
WIDTH, HEIGHT = 480, 832
LOOK = (
    "Live-action photorealistic science-fiction commercial, natural material texture, "
    "original minimalist near-future design, near-black graphite, muted steel blue "
    "and disciplined deep amber-gold light, clean architectural geometry, cinematic "
    "contrast, physically plausible reflections, restrained volumetric haze, subtle "
    "film grain, stable camera, no excessive bloom, vertical composition. "
)
HERO = (
    "One ordinary Vietnamese man in his early thirties, average build, short black "
    "hair, a plain matte-black mid-length high-collared coat, black trousers and black "
    "boots, no logos or accessories. Same wardrobe and silhouette. "
)
NEGATIVE = (
    "cartoon, illustration, anime, game graphics, plastic face, malformed hands, "
    "duplicated people, unstable changing clothing, incoherent anatomy, jerky motion, "
    "flickering, fast camera shake, clutter, garish colors, oversaturated neon, "
    "random text, typography, watermarks, brand marks, logos"
)
SHOTS = {
    "01": dict(title="The Ordinary World", start=0, duration=5, seed=42,
        prompt=HERO + LOOK + (
            "Night in a modest contemporary apartment; he sits at a desk with his "
            "smartphone resting in his hands. Medium close shot, three-quarter side "
            "view, face in shadow, phone near lower center. He lifts the phone and "
            "taps the screen once; warm golden light softly illuminates his face. "
            "Camera makes a very slow smooth dolly toward his shoulder. Dark window, "
            "realistic skin, intimate quiet atmosphere. End with golden light filling "
            "the center of the frame. Single continuous take, real subtle movement."
        )),
    "02": dict(title="The Awakening", start=5, duration=5, seed=42,
        prompt=HERO + LOOK + (
            "From behind at shoulder height, the man stands in a dark minimal room. "
            "An abstract warm golden rectangular portal opens ahead; tiny luminous "
            "particles peel away from the walls and drift inward, revealing a vast "
            "black geometric corridor. He takes two measured steps toward the portal. "
            "The camera follows slowly at walking speed in one uninterrupted forward "
            "dolly. Keep his silhouette and coat intact, hands down. End on a bright "
            "warm amber doorway in the upper center."
        )),
    "03": dict(title="The Binance Universe", start=10, duration=5, seed=42,
        prompt=HERO + LOOK + (
            "Wide establishing shot from behind a small human silhouette standing on "
            "a monumental elevated platform overlooking an original futuristic city. "
            "Four distinct graphite towers have elegant silhouettes: a payment hub, "
            "a knowledge archive, a secure wallet vault, and an advanced computing "
            "center, represented architecture only, without any lettering or icons. "
            "Thin warm golden streams flow along bridges between the towers. The "
            "camera glides smoothly forward and slightly upward, revealing enormous "
            "depth. Animated light sweeps through connected structures; a readable, "
            "sophisticated skyline, not a busy cyberpunk street."
        )),
    "04": dict(title="Build the Future", start=15, duration=6, seed=42,
        prompt=HERO + LOOK + (
            "Rear three-quarter medium-wide view inside a monumental circular "
            "graphite chamber. A huge delicate holographic Earth made of amber-gold "
            "points floats ahead of the man. He slowly extends one hand toward the "
            "globe without a close-up of fingers; as his hand approaches, arcs of "
            "light spread gently across continents and thousands of network nodes "
            "illuminate. The globe rotates slowly. Camera tracks forward and curves "
            "slightly to the right behind his shoulder. A brilliant but controlled "
            "warm glow expands across the chamber at the end. No text or interface."
        )),
}
VO = [(0.65, "Every future begins with a choice."),
      (10.35, "A world without boundaries."),
      (15.35, "Don't wait for the future. Build it.")]


def _run(*args):
    return subprocess.run([str(a) for a in args], check=True)


def probe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format",
        "-of", "json", str(path)], text=True)
    return json.loads(out)


def video_ok(path, min_seconds):
    try:
        data = probe(path)
        v = next(s for s in data["streams"] if s["codec_type"] == "video")
        return (float(data["format"]["duration"]) >= min_seconds - 0.1
                and int(v["width"]) > 0 and int(v["height"]) > 0
                and Path(path).stat().st_size > 0)
    except (OSError, ValueError, KeyError, StopIteration, subprocess.CalledProcessError):
        return False


def asset_dir(project=KAGGLE_PROJECT, kind="video"):
    path = Path(project) / "assets" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def scene_path(scene, project=KAGGLE_PROJECT):
    return asset_dir(project) / f"scene_{scene}.mp4"


def render_scene(scene, pipe, project=KAGGLE_PROJECT, steps=30,
                 seed=None, overwrite=False):
    """Render one approved shot with the existing notebook's loaded WanPipeline."""
    import torch
    from diffusers.utils import export_to_video
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Do not start a CPU render.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and ffprobe are required.")
    scene = str(scene).zfill(2)
    spec = SHOTS[scene]
    target = scene_path(scene, project)
    sidecar = target.with_suffix(".json")
    actual_seed = spec["seed"] if seed is None else int(seed)
    if target.exists() and not overwrite:
        if video_ok(target, spec["duration"]) and sidecar.exists():
            print(f"ALREADY COMPLETE: {target}", flush=True)
            return target
        raise RuntimeError(f"Existing unverified asset: {target}; inspect it or set overwrite=True.")
    partial = target.with_name(target.stem + ".partial.mp4")
    partial.unlink(missing_ok=True)
    # Wan 2.1 accepts frame counts 4n+1. 81 and 97 preserve 5 and 6 seconds.
    frames_requested = spec["duration"] * FPS + 1
    t0 = time.monotonic()
    print(f"RENDERING {scene} | {spec['title']} | {frames_requested} frames | {steps} steps", flush=True)
    print("Provider Wan 2.1 / local Kaggle CUDA / no paid API", flush=True)
    with torch.inference_mode():
        frames = pipe(
            prompt=spec["prompt"], negative_prompt=NEGATIVE,
            height=HEIGHT, width=WIDTH, num_frames=frames_requested,
            num_inference_steps=int(steps), guidance_scale=5.0,
            generator=torch.Generator(device="cpu").manual_seed(actual_seed)
        ).frames[0]
    # Keep the original native footage. Do not claim it is native Full HD.
    export_to_video(frames, str(partial), fps=FPS)
    del frames
    if not video_ok(partial, spec["duration"]):
        raise RuntimeError(f"Generated file failed ffprobe: {partial}")
    info = probe(partial)
    metadata = dict(scene=scene, title=spec["title"], start=spec["start"],
                    duration_target=spec["duration"], model=MODEL, mode="text-to-video",
                    seed=actual_seed, steps=int(steps), width=WIDTH, height=HEIGHT,
                    fps=FPS, prompt=spec["prompt"], negative_prompt=NEGATIVE,
                    render_seconds=round(time.monotonic() - t0, 1),
                    actual_duration=float(info["format"]["duration"]),
                    api_cost_usd=0, review_status="awaiting_visual_review")
    os.replace(partial, target)
    sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"RENDER SUCCESSFUL: {target}", flush=True)
    return target


def status(project=KAGGLE_PROJECT):
    result = {}
    for sid, spec in SHOTS.items():
        path = scene_path(sid, project)
        result[sid] = "ready for visual review" if video_ok(path, spec["duration"]) else "not rendered"
        print(sid, spec["title"], result[sid])
    return result


def brand_card(project=KAGGLE_PROJECT, size=(1080, 1920), logo_png=None):
    """Create a genuine 4-second animated end-card asset; no AI text rendering.

    The default symbol is a geometric approximation, not a supplied official
    artwork. Pass a transparent approved PNG to replace it.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    w, h = size
    scale = w / 1080
    out = asset_dir(project) / "scene_05_brand.mp4"
    partial = out.with_name("scene_05_brand.partial.mp4")
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if not Path(font_path).exists():
        raise RuntimeError("Install DejaVu Sans Bold or adjust font_path.")
    def font(s):
        return ImageFont.truetype(font_path, max(1, round(s * scale)))
    def centered(draw, s, yy, f, fill):
        box = draw.textbbox((0, 0), s, font=f)
        draw.text(((w - (box[2]-box[0]))/2-box[0], yy-box[1]), s, font=f, fill=fill)
    gold = (240,185,11)
    yy, xx = np.ogrid[:h,:w]
    cy = h * .44
    r = np.sqrt(((xx-w/2)/(w*.65))**2 + ((yy-cy)/(h*.47))**2)
    glow = np.exp(-3.8*r*r)
    bg = np.zeros((h,w,3), dtype=np.uint8)
    bg[:,:,0] = (3+8*glow).astype("uint8")
    bg[:,:,1] = (4+5*glow).astype("uint8")
    bg[:,:,2] = (6+1*glow).astype("uint8")
    base = Image.fromarray(bg, "RGB")
    rng = np.random.default_rng(87)
    n = 240
    angles = rng.uniform(0, math.tau, n)
    radii = rng.uniform(.25, 1.25, n)*w
    px = w/2 + np.cos(angles)*radii
    py = cy + np.sin(angles)*radii
    tx = w/2 + rng.normal(0, 64*scale, n)
    ty = cy + rng.normal(0, 64*scale, n)
    # Four surrounding elements and central diamond. No text is generated by Wan.
    def diamond(cx, cy_, r_):
        return [(cx,cy_-r_), (cx+r_,cy_), (cx,cy_+r_), (cx-r_,cy_)]
    def symbol(draw, col):
        u = 34*scale
        def xy(points):
            return [(w/2+x*u, cy+y*u) for x,y in points]
        draw.polygon(xy([(-2,-1),(0,-3),(2,-1),(1.3,-.3),(0,-1.6),(-1.3,-.3)]), fill=col)
        draw.polygon(xy([(-2,1),(0,3),(2,1),(1.3,.3),(0,1.6),(-1.3,.3)]), fill=col)
        for x in [-3,0,3]:
            draw.polygon(diamond(w/2+x*u, cy,.7*u), fill=col)
    logo = None
    if logo_png:
        logo = Image.open(logo_png).convert("RGBA")
        logo.thumbnail((round(250*scale),round(250*scale)), Image.Resampling.LANCZOS)
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
           "-s",f"{w}x{h}","-r",str(FINAL_FPS),"-i","-","-an","-c:v","libx264",
           "-preset","fast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(partial)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for k in range(4*FINAL_FPS):
            t = k/FINAL_FPS
            frame = base.copy()
            d = ImageDraw.Draw(frame)
            p = min(1, t/1.55)
            ease = p*p*(3-2*p)
            particle_alpha = max(0, min(1, t/.2)) * max(0, 1-(t-1.15)/.7)
            if t < 1.85:
                for i in range(n):
                    x = px[i]*(1-ease)+tx[i]*ease
                    y = py[i]*(1-ease)+ty[i]*ease
                    c = int(min(1,particle_alpha)*rng.uniform(.4,1)*240)
                    rr = (1.0+1.3*(i%3))*scale
                    d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=(c,int(c*.65),int(c*.045)))
            a = min(1,max(0,(t-0.6)/.95))
            if logo:
                layer=logo.copy()
                layer.putalpha(layer.getchannel("A").point(lambda v: round(v*a)))
                frame.paste(layer,(round(w/2-layer.width/2),round(cy-layer.height/2)),layer)
            else:
                symbol(d,tuple(round(c*a) for c in gold))
            a = min(1,max(0,(t-1.15)/.5))
            centered(d,"BINANCE",h*.525,font(65),tuple(round(c*a) for c in gold))
            a = min(1,max(0,(t-1.45)/.45))
            centered(d,"ENTER THE FUTURE.",h*.60,font(39),tuple(round(c*a) for c in (237,241,245)))
            proc.stdin.write(frame.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
    if rc or not video_ok(partial,4):
        raise RuntimeError("Brand card render failed")
    os.replace(partial,out)
    out.with_suffix(".json").write_text(json.dumps({
        "source": "programmatic particles and typography",
        "logo": "user-supplied PNG" if logo else "geometric approximation; verify before posting",
        "duration":4,"fps":FINAL_FPS,"width":w,"height":h},indent=2))
    print(f"BRAND CARD READY: {out}")
    return out


def sound_bed(project=KAGGLE_PROJECT):
    """An original, synthesized sound-design bed: no stock-film music or API."""
    import numpy as np
    import wave
    sr = 48000
    t = np.arange(sr*25,dtype=np.float64)/sr
    rng = np.random.default_rng(2026)
    # Warm low drones, gradually expanding harmonics and a restrained pulse.
    env = np.minimum(t/2,1)*np.minimum((25-t)/.8,1)
    expansion = .18+.82*np.clip((t-4)/16,0,1)
    y = .060*np.sin(2*np.pi*55*t) + .025*np.sin(2*np.pi*82.4069*t)
    for f,g in [(110,.045),(164.8138,.025),(220,.016),(329.6276,.007)]:
        y += g*expansion*np.sin(2*np.pi*f*t+.35*np.sin(2*np.pi*.13*t))
    y *= env
    for ts in np.arange(5,21,.625):
        z=t-ts; active=(z>=0)&(z<.22)
        y[active] += .036*np.sin(2*np.pi*110*z[active])*np.exp(-20*z[active])
    for ts,amp in [(5,.14),(10,.15),(15,.18),(20.85,.30)]:
        z = t - ts
        m = (z>=0)&(z<1.5)
        a = z[m]
        y[m] += amp*np.exp(-3.4*a)*np.sin(2*np.pi*(72*a-12*a*a))
        y[m] += .022*np.exp(-7*a)*rng.standard_normal(len(a))
    # Subtle whooshes before visual cut points.
    for ts in [5,10,15,21]:
        m=(t>=ts-.65)&(t<ts)
        a=(t[m]-(ts-.65))/.65
        noise=rng.standard_normal(len(a))
        y[m] += .009*np.sin(np.pi*a)*noise
    y *= np.minimum((25-t)/.2,1)
    y = np.tanh(y*1.7)*.65
    samples=(np.clip(y,-1,1)*32767).astype("<i2")
    out=asset_dir(project,"audio")/"original_sound_bed.wav"
    with wave.open(str(out),"wb") as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes(samples.tobytes())
    print(f"SOUND BED READY: {out}")
    return out


def review_cut(project=KAGGLE_PROJECT, voice_paths=None, approved=False):
    """External FFmpeg assembly for review only, never an OpenMontage final.
    Call only after all source shots have been watched and explicitly approved.
    Pass 3 narration files (WAV/MP3) in script order for a voiced proof.
    """
    if not approved:
        raise ValueError("Watch all 4 shots first; set approved=True only after review.")
    project=Path(project)
    shots=[scene_path(s,project) for s in SHOTS]
    for (sid,spec),path in zip(SHOTS.items(),shots):
        if not video_ok(path,spec["duration"]):
            raise RuntimeError(f"Missing/unverified motion scene {sid}: {path}")
    end=asset_dir(project)/"scene_05_brand.mp4"
    if not video_ok(end,4):
        end=brand_card(project)
    music=sound_bed(project)
    out=project/"renders";out.mkdir(parents=True,exist_ok=True)
    tmp=out/"review_segments";tmp.mkdir(exist_ok=True)
    durations=[5,5,5,6,4]
    normalized=[]
    for i,(src,sec) in enumerate(zip(shots+[end],durations)):
        dest=tmp/f"{i:02d}.mp4"
        # Exact 9:16 center crop, Lanczos scale, 24 fps delivery. Frame repetition
        # for 16fps source (not optical-flow interpolation).
        _run("ffmpeg","-v","error","-y","-i",src,"-an","-vf",
             "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
             "crop=1080:1920,setsar=1,fps=24",
             "-t",sec,"-c:v","libx264","-preset","fast","-crf","18",
             "-pix_fmt","yuv420p",dest)
        normalized.append(dest)
    listing=tmp/"concat.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in normalized))
    silent=tmp/"picture.mp4"
    _run("ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",listing,"-c","copy",silent)
    voices=[] if voice_paths is None else [Path(p) for p in voice_paths]
    if voices and (len(voices)!=3 or not all(p.is_file() for p in voices)):
        raise ValueError("Supply exactly 3 existing voice clips, or omit voice_paths for music-only review.")
    args=["ffmpeg","-v","error","-y","-i",silent,"-i",music]
    if voices:
        for p in voices: args.extend(["-i",p])
        filters=["[1:a]volume=0.60[bed]"]
        for i,((start,_),p) in enumerate(zip(VO,voices),2):
            delay=round(start*1000)
            filters.append(f"[{i}:a]aresample=48000,adelay={delay}:all=1,apad[v{i}]")
        filters.append("[bed][v2][v3][v4]amix=inputs=4:duration=first:normalize=0,alimiter=limit=0.85[m]")
        args.extend(["-filter_complex",";".join(filters),"-map","0:v","-map","[m]"])
    else:
        args.extend(["-map","0:v","-map","1:a"])
    final=out/("enter_the_future_voiced_review.mp4" if voices else "enter_the_future_music_only_review.mp4")
    partial=final.with_name(final.stem+".partial.mp4")
    _run(*args,"-t","25","-c:v","copy","-c:a","aac","-b:a","192k","-movflags","+faststart",partial)
    data=probe(partial)
    video=next(s for s in data["streams"] if s["codec_type"]=="video")
    has_audio=any(s["codec_type"]=="audio" for s in data["streams"])
    if (video["width"],video["height"],video["r_frame_rate"])!=(1080,1920,"24/1") or abs(float(data["format"]["duration"])-25)>.1 or not has_audio:
        raise RuntimeError("Review encode failed final technical checks")
    _run("ffmpeg","-v","error","-i",partial,"-f","null","-")
    os.replace(partial,final)
    print(f"REVIEW CUT READY: {final}")
    print("NOT A PUBLISH APPROVAL. Review identity, motion, logo and audio before delivery.")
    return final
