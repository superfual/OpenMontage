"""THE FIRST BLOCK — 30s original I2V commercial. Standalone Kaggle render.
All outputs are review cuts; never auto-publish. Keeps V1 and motion proof intact.
"""
from __future__ import annotations
import argparse, gc, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time, wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path("/kaggle/working/OpenMontage/projects/binance-first-block-v2")
MODEL = "Lightricks/LTX-Video-0.9.5"
FPS, NATIVE_FPS, W, H = 24, 16, 1080, 1920
SHOTS = [
    ("01", "The Divide", 5, "A lone black-coated builder stands at the edge of a vast canyon, holding one amber-lit steel cube. Slow cinematic dolly forward from behind, drifting haze and wind gently moving his coat. He raises the cube slightly and looks toward the unreachable city. Keep the person, cube and solid architecture consistent. One continuous photoreal take."),
    ("02", "The First Block", 5, "Macro continuous shot of the black gloved hand lowering the glowing graphite cube vertically into the matching square socket. Cube seats flush with precision, fingers release and withdraw. Gold energy ignites along the metal groove. Slow steady camera push, physically realistic metal and reflections, no deformation."),
    ("03", "The Chain Reaction", 6, "Photoreal continuous tracking shot over a vast unfinished steel bridge. The nearest tilted massive slab rotates flat and locks with mechanical precision. Successive slabs align in sequence toward the distant city. Gold light runs along the central seam. Low camera glides forward. Fixed skyline, atmospheric fog, solid architecture, no cuts."),
    ("04", "The Network Awakens", 6, "A spectacular continuous aerial crane flight above the now-complete steel bridge and two cities. A wave of warm golden light flows along the bridge and branches outward through interconnected roads and skyscrapers. Camera rises smoothly to reveal the immense network. Fixed architecture, realistic haze and reflections, photoreal cinematic scale."),
    ("05", "Together", 4, "Steady slow tracking shot from behind the same dark-coated builder walking forward on a completed steel bridge toward the illuminated city. Other people cross naturally in both directions. Coats move gently in a breeze, warm light reflects on wet steel, subtle atmospheric fog. Natural walking and stable anatomy. One continuous shot."),
]
NEGATIVE = "flicker, morphing architecture, melting metal, distorted hands, extra limbs, teleportation, camera shake, sudden cuts, unreadable text, watermark, cartoon, oversaturated neon"
PRESETS = {"standard": (384,672,20), "quality": (480,832,30)}
VO = [(0.9,4.3,"Every future begins with a choice."),(6.3,8.7,"One block."),(16.8,20.8,"A world without boundaries."),(22.0,25.85,"Don't wait for the future. Build it.")]
VOICE = "en_US-ljspeech-medium"
VOICE_REPO = "rhasspy/piper-voices"
VOICE_DIR = "en/en_US/ljspeech/medium"

def run(*args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)

def probe(p):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(p)],text=True))

def verify(p,duration, audio=False):
    info=probe(p)
    v=next(s for s in info["streams"] if s["codec_type"]=="video")
    if (v["width"],v["height"],v["r_frame_rate"]) != (W,H,f"{FPS}/1"):
        raise RuntimeError(f"Incorrect video format: {p}")
    if abs(float(info["format"]["duration"])-duration) > 0.10:
        raise RuntimeError(f"Incorrect duration: {p}")
    if int(v.get("nb_frames",round(float(v["duration"])*FPS))) != duration*FPS:
        raise RuntimeError(f"Incorrect frame count: {p}")
    if audio and not any(s["codec_type"]=="audio" for s in info["streams"]):
        raise RuntimeError("Audio track missing")
    run("ffmpeg","-v","error","-xerror","-i",p,"-f","null","-")
    return info

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_assets():
    manifest=json.loads((HERE/"keyframes"/"sha256.json").read_text())
    for sid, *_ in SHOTS:
        path=HERE/"keyframes"/f"scene_{sid}.jpg"
        if sha(path)!=manifest[path.stem]:
            raise RuntimeError(f"Keyframe checksum failed: {path}")
    return manifest

def encode(source, target, seconds, still=False):
    tmp=target.with_name(target.stem+".partial.mp4")
    vf=f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,fps={FPS},format=yuv420p"
    opts=["-loop","1","-framerate",str(FPS)] if still else []
    run("ffmpeg","-v","error","-y",*opts,"-i",source,"-vf",vf,"-an","-frames:v",seconds*FPS,
        "-c:v","libx264","-preset","fast","-crf",18,"-threads",4,"-movflags","+faststart",tmp)
    verify(tmp,seconds)
    os.replace(tmp,target)

def render(project,preset,manifest,only=None,animatic=False,assemble_only=False):
    from PIL import Image,ImageOps
    import numpy as np
    folder=project/"assets"/"video"/("animatic" if animatic else preset)
    folder.mkdir(parents=True,exist_ok=True)
    width,height,steps=PRESETS[preset]
    pipe=None
    result=[]
    try:
        for sid,title,seconds,prompt in SHOTS:
            if only and sid not in only: continue
            imagepath=HERE/"keyframes"/f"scene_{sid}.jpg"
            target=folder/f"scene_{sid}.mp4"
            signature=dict(model=MODEL,preset=preset,seed=20261218+int(sid)-3,keyframe=manifest[imagepath.stem],
                           prompt=prompt,negative=NEGATIVE,seconds=seconds,steps=steps,mode="animatic" if animatic else "I2V")
            meta=target.with_suffix(".json")
            if target.exists() and meta.exists():
                try:
                    if json.loads(meta.read_text())==signature:
                        verify(target,seconds)
                        print(f"RESUME | {sid} verified",flush=True); result.append(target); continue
                except Exception as e:
                    print(f"Invalid checkpoint {sid}: {e}",flush=True)
            if assemble_only: raise RuntimeError(f"Missing verified checkpoint {sid}; rerun without --assemble-only")
            print(f"SCENE {sid}/05 | {title} | {seconds}s",flush=True)
            if animatic:
                encode(imagepath,target,seconds,still=True)
            else:
                if pipe is None:
                    import torch
                    from diffusers import LTXImageToVideoPipeline
                    from diffusers.utils import export_to_video
                    if not torch.cuda.is_available():
                        raise RuntimeError("Enable Kaggle GPU T4; no CPU fallback")
                    free,total=torch.cuda.mem_get_info(0)
                    if free/2**30<11: raise RuntimeError("GPU has less than 11 GiB available; stop other GPU processes")
                    dtype=torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
                    print(f"LOADING MODEL ONCE | {torch.cuda.get_device_name(0)} | {dtype}",flush=True)
                    pipe=LTXImageToVideoPipeline.from_pretrained(MODEL,torch_dtype=dtype,low_cpu_mem_usage=True)
                    pipe.enable_model_cpu_offload()
                    if hasattr(pipe.vae,"enable_tiling"): pipe.vae.enable_tiling()
                    if hasattr(pipe.vae,"enable_slicing"): pipe.vae.enable_slicing()
                token_count=len(pipe.tokenizer(prompt).input_ids)
                if token_count>128: raise RuntimeError(f"Shot {sid} prompt exceeds 128 tokens: {token_count}")
                num_frames=seconds*NATIVE_FPS+1
                image=ImageOps.fit(Image.open(imagepath).convert("RGB"),(width,height),method=Image.Resampling.LANCZOS)
                print(f"MODEL READY | {sid} | {width}x{height} | {num_frames} frames | {steps} steps | {token_count} tokens",flush=True)
                try:
                    with torch.inference_mode():
                        frames=pipe(image=image,prompt=prompt,negative_prompt=NEGATIVE,width=width,height=height,
                                    num_frames=num_frames,frame_rate=NATIVE_FPS,num_inference_steps=steps,
                                    guidance_scale=3.0,decode_timestep=0.05,decode_noise_scale=0.025,
                                    generator=torch.Generator(device="cuda:0").manual_seed(signature["seed"]),output_type="pil").frames[0]
                    if len(frames)<seconds*NATIVE_FPS or any(np.asarray(frames[i],dtype=np.float32).std()<2 for i in (0,len(frames)//2,len(frames)-1)):
                        raise RuntimeError("Invalid model output: review GPU/FP16 compatibility")
                    raw=folder/f"scene_{sid}_native.mp4"
                    part=raw.with_name(raw.stem+".partial.mp4")
                    export_to_video(frames,str(part),fps=NATIVE_FPS)
                    os.replace(part,raw)
                    del frames
                    encode(raw,target,seconds)
                    torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError as exc:
                    raise RuntimeError(f"GPU OOM in scene {sid}; completed shots are checkpointed. Do not blindly rerender.") from exc
            meta.write_text(json.dumps(signature,indent=2))
            print(f"SCENE COMPLETE | {target}",flush=True)
            result.append(target)
    finally:
        if pipe is not None:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
    return result, folder

def brand_card(folder, logo_path=None):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    path=folder/"scene_06_brand.mp4"
    tmp=path.with_name(path.stem+".partial.mp4")
    # Pillow's bundled scalable default is a robust fallback on Kaggle.
    def font(size):
        for candidate in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                          "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
                          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
            if Path(candidate).exists(): return ImageFont.truetype(candidate,size)
        return ImageFont.load_default(size=size)
    name_font,sub_font=font(101),font(43)
    gold=(240,185,11)
    cy=793
    yy,xx=np.ogrid[:H,:W]
    glow=np.exp(-(((xx-W/2)/520)**2+((yy-cy)/760)**2)*2.6)
    bg=np.stack([(5+11*glow),(6+8*glow),(9+2*glow)],axis=-1).astype("uint8")
    bg=Image.fromarray(bg)
    rng=np.random.default_rng(2107)
    n=180
    a=rng.uniform(0,2*np.pi,n); radius=rng.uniform(260,1100,n)
    xs=W/2+np.cos(a)*radius; ys=cy+np.sin(a)*radius
    tx=W/2+rng.normal(0,87,n); ty=cy+rng.normal(0,87,n)
    logo=None
    if logo_path:
        logo=Image.open(logo_path).convert("RGBA"); logo.thumbnail((310,310))
    def xy(points):
        return [(W/2+x*43,cy+y*43) for x,y in points]
    def diamond(d,x,y,r,c):
        d.polygon(xy([(x,y-r),(x+r,y),(x,y+r),(x-r,y)]),fill=c)
    def center(d,text,y,f,color):
        b=d.textbbox((0,0),text,font=f)
        d.text(((W-b[2]+b[0])/2-b[0],y-b[1]),text,font=f,fill=color)
    def col(c,alpha):
        return tuple(round(c[i]*alpha+(6,7,9)[i]*(1-alpha)) for i in range(3))
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{W}x{H}",
         "-framerate",str(FPS),"-i","-","-an","-c:v","libx264","-threads","4","-preset","fast","-crf","18",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for k in range(4*FPS):
            t=k/FPS; img=bg.copy(); d=ImageDraw.Draw(img)
            progress=min(1,t/1.3); progress=progress*progress*(3-2*progress)
            p_alpha=max(0,min(1,t/.1,(1.65-t)/.5))
            if p_alpha:
                for i in range(n):
                    x=xs[i]*(1-progress)+tx[i]*progress; y=ys[i]*(1-progress)+ty[i]*progress
                    r=1.0+(i%3)*.8
                    d.ellipse((x-r,y-r,x+r,y+r),fill=col(gold,p_alpha*(.4+.1*(i%5))))
            alpha=min(1,max(0,(t-.55)/.8))
            if logo:
                layer=logo.copy(); layer.putalpha(layer.getchannel("A").point(lambda v:round(v*alpha)))
                img.paste(layer,(round(W/2-layer.width/2),round(cy-layer.height/2)),layer)
            else:
                c=col(gold,alpha)
                # Geometric approximation, replace with an approved official PNG before publication.
                d.polygon(xy([(-2,-1),(0,-3),(2,-1),(1.25,-.25),(0,-1.5),(-1.25,-.25)]),fill=c)
                d.polygon(xy([(-2,1),(0,3),(2,1),(1.25,.25),(0,1.5),(-1.25,.25)]),fill=c)
                for x in [-3,0,3]: diamond(d,x,0,.72,c)
            center(d,"BINANCE",1001,name_font,col(gold,min(1,max(0,(t-1)/.55))))
            center(d,"ENTER THE FUTURE.",1137,sub_font,col((235,240,246),min(1,max(0,(t-1.25)/.55))))
            proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close(); rc=proc.wait()
    if rc: raise RuntimeError("Brand card FFmpeg failed")
    verify(tmp,4); os.replace(tmp,path)
    return path

def write_wav(path,signal,sr=48000):
    import numpy as np
    data=(np.clip(signal,-.99,.99)*32767).astype("<i2")
    with wave.open(str(path),"wb") as f:
        f.setnchannels(2 if data.ndim==2 else 1); f.setsampwidth(2); f.setframerate(sr); f.writeframes(data.tobytes())

def voice_lines(folder):
    from huggingface_hub import hf_hub_download
    # Use an optional CPU-only Piper local voice. No paid inference API.
    module=next((name for name in ("piper_tts","piper") if importlib.util.find_spec(name)),None)
    if module is None: raise RuntimeError("piper-tts not installed")
    model=Path(hf_hub_download(VOICE_REPO,f"{VOICE_DIR}/{VOICE}.onnx",revision="v1.0.0"))
    hf_hub_download(VOICE_REPO,f"{VOICE_DIR}/{VOICE}.onnx.json",revision="v1.0.0")
    result=[]
    for i,(_,_,line) in enumerate(VO):
        out=folder/f"voice_{i+1}.wav"
        run(sys.executable,"-m",module,"-m",model,"-f",out,"--",line,timeout=180)
        result.append(out)
    return result

def sound_design(folder, no_voice=False):
    import numpy as np
    sr=48000
    t=np.arange(sr*30,dtype=np.float64)/sr
    rng=np.random.default_rng(20261218)
    y=np.zeros_like(t)
    # Original music: slowly expanding minor-to-major harmonic arc with bass pulse.
    for start,end,notes in [(0,10,[55,82.41,110,130.81,164.81]),(10,16,[65.41,98,130.81,164.81,196]),(16,22,[73.42,110,146.83,174.61,220]),(22,30,[55,82.41,110,138.59,164.81,220])]:
        m=(t>=start)&(t<end); z=t[m]-start
        env=np.minimum(z/.75,1)*np.minimum((end-start-z)/.6,1)
        chord=sum((.050/(1+i*.65))*np.sin(2*np.pi*f*z+.17*np.sin(2*np.pi*(.09+i*.02)*z)) for i,f in enumerate(notes))
        y[m]+=env*chord*(.6+.4*start/22)
    for ts in np.arange(10.1,25.5,.5):
        m=(t>=ts)&(t<ts+.29); z=t[m]-ts
        y[m]+=.055*np.exp(-8*z)*np.sin(2*np.pi*70*z)
    # Mechanical impacts pulse through the chain; bass hit, metallic ringing and filtered noise.
    for ts,amp in [(5,.09),(8.85,.24),(10,.24),(11,.15),(12,.18),(13,.20),(14,.22),(15,.25),(16,.32),(22,.20),(26,.34)]:
        m=(t>=ts)&(t<ts+1.3); z=t[m]-ts
        y[m]+=amp*np.exp(-4*z)*np.sin(2*np.pi*(75*z-16*z*z))
        y[m]+=.035*np.exp(-12*z)*np.sin(2*np.pi*615*z)+.027*np.exp(-14*z)*rng.normal(size=len(z))
    for ts in (5,10,16,22,26):
        m=(t>=ts-.7)&(t<ts); z=(t[m]-ts+.7)/.7
        noise=rng.normal(size=len(z)); low=np.convolve(noise,np.ones(45)/45,mode="same")
        y[m]+=.13*np.sin(np.pi*z)*low
    y*=np.minimum(t/.45,1)*np.minimum((30-t)/.65,1)
    # Soft stereo ambience, centered bass and narration.
    stereo=np.column_stack([y,np.roll(y,13)])*.85
    voice_ok=False
    if not no_voice:
        try:
            sources=voice_lines(folder)
            for (start,end,line),source in zip(VO,sources):
                d=float(probe(source)["format"]["duration"])
                tempo=max(1.0,d/(end-start-.12))
                if tempo>1.7: raise RuntimeError(f"Line does not fit: {line}")
                pcm=subprocess.check_output(["ffmpeg","-v","error","-i",str(source),"-af",f"atempo={tempo:.4f},highpass=f=75,lowpass=f=8500","-ar",str(sr),"-ac","1","-f","f32le","-"])
                v=np.frombuffer(pcm,dtype="<f4"); begin=round(start*sr)
                if len(v)==0 or np.max(np.abs(v))<.0001: raise RuntimeError("Empty voice audio")
                v=v[:min(round((end-start)*sr),len(v))]
                v=v/max(.05,np.max(np.abs(v)))*.37
                fade=min(len(v)//2,int(sr*.025))
                if fade: v[:fade]*=np.linspace(0,1,fade); v[-fade:]*=np.linspace(1,0,fade)
                stereo[begin:begin+len(v)]*=.42
                stereo[begin:begin+len(v)]+=v[:,None]
            voice_ok=True
        except Exception as exc:
            print(f"VOICE UNAVAILABLE: {exc}. Creating clearly labeled music-only cut; rerun assembly later.",flush=True)
            stereo=np.column_stack([y,np.roll(y,13)])*.85
    peak=float(np.max(np.abs(stereo)))
    stereo*=min(1.0,.89/max(peak,.001))
    wav=folder/"original_score_and_sfx.wav"
    write_wav(wav,stereo)
    # Provide a replaceable VO script/sidecar; not burned onto video.
    (folder/"narration.txt").write_text("\n".join(f"{a:.1f}-{b:.1f}s | {s}" for a,b,s in VO))
    return wav,voice_ok

def assembly(project,shots,folder,animatic,no_voice,logo):
    assert len(shots)==5
    cards=brand_card(folder,logo)
    audio,vo=sound_design(folder,no_voice=no_voice or animatic)
    out=project/"renders"; out.mkdir(parents=True,exist_ok=True)
    label="animatic" if animatic else ("voiced_review" if vo else "music_only_review")
    target=out/f"THE_FIRST_BLOCK_{folder.name}_{label}.mp4"
    tmp=target.with_name(target.stem+".partial.mp4")
    # Inputs have identical dimensions, codec, frame rate and durations.
    concat=folder/"concat.txt"; concat.write_text("".join(f"file '{str(p.resolve())}'\n" for p in [*shots,cards]))
    run("ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",concat,"-i",audio,"-map","0:v:0","-map","1:a:0",
        "-c:v","copy","-c:a","aac","-b:a","192k","-ar","48000","-t","30","-movflags","+faststart",tmp)
    info=verify(tmp,30,audio=True); os.replace(tmp,target)
    src_width,src_height,steps=PRESETS.get(folder.name,(0,0,0))
    report=dict(title="BINANCE — ENTER THE FUTURE / THE FIRST BLOCK",duration=30,frames=720,output=str(target),
                resolution=[W,H],fps=FPS,audio="voice+original score/SFX" if vo else "original score/SFX only",
                source="static animatic" if animatic else f"LTX image-to-video {src_width}x{src_height}, 16fps; upscaled, frame repetition",
                logo="supplied PNG" if logo else "geometric approximation; verify against official artwork",
                status="awaiting visual and audio review; not publish approval")
    target.with_suffix(".json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print("FINAL REVIEW CUT READY:",target,flush=True)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    return target

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--preset",choices=PRESETS,default="standard"); p.add_argument("--project",type=Path,default=PROJECT)
    p.add_argument("--only",nargs="+",choices=[s[0] for s in SHOTS]); p.add_argument("--assemble-only",action="store_true")
    p.add_argument("--animatic",action="store_true",help="Static CPU test, not film")
    p.add_argument("--no-voice",action="store_true"); p.add_argument("--logo",type=Path)
    a=p.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"): raise RuntimeError("FFmpeg/ffprobe missing")
    manifest=check_assets()
    if sum(s[2] for s in SHOTS)+4!=30: raise AssertionError("Timeline not 30 seconds")
    shots,folder=render(a.project,a.preset,manifest,a.only,a.animatic,a.assemble_only)
    if a.only: return
    assembly(a.project,shots,folder,a.animatic,a.no_voice,a.logo)
if __name__=="__main__": main()
