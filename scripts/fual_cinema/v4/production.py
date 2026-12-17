"""THE FIRST BLOCK V4 — short-shot production, single GPU load and resumable files.
No voice synthesis; the approved bridge clip is bit-for-bit preserved as input.
The output is a submission candidate, pending human review of motion/music/brand.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v3"))
import editorial_cut as edit

MODEL="Lightricks/LTX-Video-0.9.5"
SIZE=(384,672)
NATIVE_FPS=16
STEPS=20
APPROVED_SHA="4688df78e95ff5b6aaaa226096fd0dd4891ae9e2afcfb50b60ccd473a6aa65d2"
LOGO_SHA="593469ebe96b5cd15b7002f25286a0b2dd781c64b5ea8eedb89f6751bbfaa6a2"
SCORE_SHA="56c3e180570e273262a8e9c3c7ed87f7971bedfb06ec0af940d8523cb2259e2b"
KEYFRAMES=HERE.parent/"v2"/"keyframes"
PROMPTS={
    "01": (
        "Photoreal live-action cinema. A lone dark-coated man stands completely still at the edge of an unfinished "
        "graphite steel bridge, facing the distant city, holding a small glowing cube low at his side. "
        "Slow straight dolly forward, a little wind moves only the coat hem. Soft fog drifts below the bridge. "
        "The man, cube, bridge slabs and skyline retain their exact shapes. One stable shot, no cuts."
    ),
    "02": (
        "Live-action macro cinematography. Black leather gloved hand lowers a rigid dark steel cube the last few "
        "centimeters straight down into its matching socket. Fingers stay in place around the cube. "
        "A narrow gold seam glows brighter as metal touches metal. Locked camera, shallow depth of field, "
        "precise heavy mechanical parts, unchanged object shapes, realistic reflections. One continuous shot."
    ),
    "04": (
        "A photoreal aerial view of a finished straight steel bridge connecting two immense dark futuristic cities. "
        "The stabilized camera gently cranes upward and back to reveal the existing city network. "
        "Golden illumination travels along the center seam towards the horizon, soft mist drifts below. Skyscrapers "
        "and bridge remain solid and identical. Restrained cinematic motion, clean continuous shot, no cuts."
    ),
    "05": (
        "Photoreal cinematic rear view: the black-coated man walks slowly forward along the completed steel bridge. "
        "The camera follows smoothly at the same walking pace; distant figures move slowly towards the city. "
        "Just one or two natural small steps, coat hem moves gently. Keep clothing, bodies, bridge and skyline "
        "consistent, warm light reflects from wet graphite steel. Stable camera, no cuts."
    ),
}
NEGATIVE="morphing, melting, flicker, jitter, distortion, warped hands, extra fingers, extra limbs, sliding feet, sudden motion, camera shake, duplicate people, unstable architecture, oversaturated neon, text, watermark, illustration"
SLOTS={sid:n for sid,n,*_ in edit.TIMELINE}
IDS=list(PROMPTS)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*args,**kwargs):return subprocess.run([str(x) for x in args],check=True,**kwargs)
def preflight():
    manifest=json.loads((KEYFRAMES/"sha256.json").read_text())
    for sid in IDS:
        p=KEYFRAMES/f"scene_{sid}.jpg"
        if sha(p)!=manifest[p.stem]:raise RuntimeError(f"Keyframe hash mismatch: {p}")
    for p,h in [(HERE/"assets"/"scene_03_approved.mp4",APPROVED_SHA),(HERE/"assets"/"binance-symbol.png",LOGO_SHA),(HERE/"assets"/"titan_18s.m4a",SCORE_SHA)]:
        if sha(p)!=h:raise RuntimeError(f"Asset hash mismatch: {p}")
    approved=edit.info(HERE/"assets"/"scene_03_approved.mp4")
    v=next(x for x in approved["streams"] if x["codec_type"]=="video")
    if int(v["nb_frames"])!=72 or abs(float(approved["format"]["duration"])-3)>.01:
        raise RuntimeError("Approved scene has wrong duration")
    print("ASSETS VERIFIED | exact approved bridge + all four keyframes + logo + licensed score excerpt",flush=True)
    return manifest
def frame_count(sid):
    # LTX needs a multiple of eight plus one; round up rather than pad a short generated clip.
    return 8*math.ceil(SLOTS[sid]*NATIVE_FPS/(8*edit.FPS))+1
def signature(sid,manifest):
    return dict(model=MODEL,width=SIZE[0],height=SIZE[1],fps=NATIVE_FPS,steps=STEPS,
        frames=frame_count(sid),seed=20261218+int(sid)-3,keyframe=manifest[f"scene_{sid}"],prompt=PROMPTS[sid],
        negative=NEGATIVE,guidance=3.0,decode_timestep=.05,decode_noise_scale=.025)
def valid_native(path,sid):
    data=edit.info(path);v=next(x for x in data["streams"] if x["codec_type"]=="video")
    if (v["width"],v["height"])!=SIZE or v["r_frame_rate"]!="16/1" or int(v["nb_frames"])<frame_count(sid):
        raise RuntimeError(f"Invalid native frames: {path}")
    run("ffmpeg","-v","error","-xerror","-i",path,"-f","null","-")
def render(output,manifest,assemble_only=False):
    native=output/"native";native.mkdir(parents=True,exist_ok=True)
    paths={};pipe=None
    try:
        for i,sid in enumerate(IDS,1):
            path=native/f"scene_{sid}.mp4";meta=path.with_suffix(".json");sig=signature(sid,manifest)
            if path.exists() and meta.exists():
                try:
                    if json.loads(meta.read_text())==sig:
                        valid_native(path,sid);paths[sid]=path
                        print(f"RESUME {sid} | valid checkpoint",flush=True);continue
                except Exception as e: print(f"Checkpoint rejected {sid}: {e}",flush=True)
            if assemble_only:raise RuntimeError(f"Missing valid shot {sid}; run production normally")
            if pipe is None:
                import torch
                import numpy as np
                from PIL import Image,ImageOps
                from diffusers import LTXImageToVideoPipeline
                from diffusers.utils import export_to_video
                if not torch.cuda.is_available():raise RuntimeError("GPU not enabled. Select GPU T4 in Kaggle Settings.")
                free,total=torch.cuda.mem_get_info(0)
                if free/2**30<11:raise RuntimeError(f"Only {free/2**30:.1f} GiB VRAM free; need 11 GiB.")
                dtype=torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
                print(f"LOADING MODEL ONCE | {torch.cuda.get_device_name(0)} | {dtype}",flush=True)
                pipe=LTXImageToVideoPipeline.from_pretrained(MODEL,torch_dtype=dtype,low_cpu_mem_usage=True)
                pipe.enable_model_cpu_offload()
                if hasattr(pipe.vae,"enable_tiling"):pipe.vae.enable_tiling()
                if hasattr(pipe.vae,"enable_slicing"):pipe.vae.enable_slicing()
            print(f"RENDER {i}/4 | SCENE {sid} | {sig['frames']} frames | {STEPS} steps",flush=True)
            tokens=len(pipe.tokenizer(PROMPTS[sid]).input_ids)
            if tokens>128:raise RuntimeError(f"Prompt {sid} >128 tokens: {tokens}")
            image=ImageOps.fit(Image.open(KEYFRAMES/f"scene_{sid}.jpg").convert("RGB"),SIZE,
                method=Image.Resampling.LANCZOS)
            t0=time.monotonic()
            try:
                with torch.inference_mode():
                    frames=pipe(image=image,prompt=PROMPTS[sid],negative_prompt=NEGATIVE,
                        width=SIZE[0],height=SIZE[1],num_frames=sig["frames"],frame_rate=NATIVE_FPS,
                        num_inference_steps=STEPS,guidance_scale=3.0,decode_timestep=.05,
                        decode_noise_scale=.025,generator=torch.Generator(device="cuda:0").manual_seed(sig["seed"]),
                        output_type="pil").frames[0]
                if len(frames)<sig["frames"]:raise RuntimeError("Too few LTX frames")
                for index in (0,len(frames)//2,len(frames)-1):
                    a=np.asarray(frames[index],dtype=np.float32)
                    if not np.isfinite(a).all() or a.std()<2:raise RuntimeError("Invalid generated frames")
                part=path.with_name(path.stem+".partial.mp4")
                export_to_video(frames,str(part),fps=NATIVE_FPS);del frames
                valid_native(part,sid);os.replace(part,path)
                meta.write_text(json.dumps(sig,indent=2));paths[sid]=path
                print(f"SHOT DONE {sid} | {time.monotonic()-t0:.1f}s | {path}",flush=True)
                gc.collect();torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError as e:
                raise RuntimeError(f"GPU OOM on scene {sid}; completed scenes remain cached.") from e
    finally:
        if pipe is not None:del pipe;gc.collect();torch.cuda.empty_cache()
    return paths

def assemble(output,paths,score,test=False):
    # Every story shot is a video source. No still-image fallback in production.
    output.mkdir(parents=True,exist_ok=True);stage=output/"edit";stage.mkdir(exist_ok=True)
    score=Path(score)
    if sha(score)!=SCORE_SHA:raise RuntimeError("Score excerpt checksum mismatch")
    clips=[]
    for sid,n,*_ in edit.TIMELINE:
        p=stage/f"shot_{sid}.mp4";print(f"EDIT {sid} | {n/edit.FPS:.3f}s",flush=True)
        if sid=="brand":edit.brand(p,n,HERE/"assets"/"binance-symbol.png")
        elif sid=="03":edit.motion(HERE/"assets"/"scene_03_approved.mp4",p,n)
        else:edit.motion(paths[sid],p,n)
        clips.append(p)
    concat=stage/"timeline.txt";concat.write_text("".join(f"file '{v.name}'\n" for v in clips))
    dest=output/("CPU_EDIT_TEST.mp4" if test else "THE_FIRST_BLOCK_V4_SUBMISSION_CANDIDATE.mp4")
    tmp=dest.with_name(dest.stem+".partial.mp4")
    run("ffmpeg","-hide_banner","-loglevel","error","-y","-f","concat","-safe","0","-i",concat,
        "-i",score,"-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","copy","-t",edit.DURATION,"-movflags","+faststart",tmp)
    edit.verify(tmp,edit.DURATION*edit.FPS,True);os.replace(tmp,dest)
    credits=(edit.CREDIT+"\nSource: "+edit.MUSIC_PAGE+"\nLicense: https://creativecommons.org/licenses/by/4.0/\n"
        "Logo artwork: https://commons.wikimedia.org/wiki/File:Binance_Logo.svg (derived mark; compare official guide).\n")
    (output/"CREDITS.txt").write_text(credits)
    dest.with_suffix(".json").write_text(json.dumps(dict(duration=18,frames=432,resolution=[1080,1920],fps=24,
        story_sources="test existing clips" if test else "4 new I2V + exact approved bridge",
        native_resolution=list(SIZE),native_fps=NATIVE_FPS,voiceover=False,
        credit=credits,status="CPU wiring test only" if test else "candidate: human visual/audio and contest compliance review required"),indent=2))
    print(f"EXPORT VERIFIED | {dest}\n{credits}",flush=True)
    return dest
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("/kaggle/working/first-block-v4-output"))
    p.add_argument("--assemble-only",action="store_true")
    p.add_argument("--check-assets",action="store_true")
    args=p.parse_args();manifest=preflight()
    for sid in IDS:print(f"PLAN {sid} | {SLOTS[sid]/edit.FPS:.3f}s | {frame_count(sid)} native frames",flush=True)
    if args.check_assets:return
    args.output.mkdir(parents=True,exist_ok=True)
    score=HERE/"assets"/"titan_18s.m4a"
    sources=render(args.output,manifest,args.assemble_only)
    assemble(args.output,sources,score)
if __name__=="__main__":main()
