"""FIRST BLOCK V3 editorial review, CPU-only.
Reuses the approved 3s shot; stills receive deterministic smooth camera crops.
Not a replacement for separately approved true I2V shots. V2 is untouched.
"""
from __future__ import annotations
import argparse, math, json, os, shutil, subprocess, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

W,H,FPS=1080,1920,24
DURATION=18
MUSIC_URL="https://www.scottbuckley.com.au/library/wp-content/uploads/2018/06/sb_titan.mp3"
MUSIC_PAGE="https://www.scottbuckley.com.au/library/titan/"
MUSIC_START=146.80
CREDIT="'Titan' by Scott Buckley - released under CC-BY 4.0. www.scottbuckley.com.au. Excerpt trimmed and faded."
V2=Path(__file__).resolve().parent.parent/"v2"/"keyframes"
# Durations in exact output frames. Music accents at 3.0, 4.875, 7.875, 10.875 and 14.542s.
TIMELINE=[("01",72,1.025,1.115,(.42,.5)),("02",45,1.06,1.15,(.5,.56)),
          ("03",72,1,1,(.5,.5)),("04",72,1.14,1.035,(.5,.40)),
          ("05",88,1.025,1.09,(.50,.55)),("brand",83,1,1,(.5,.5))]
assert sum(x[1] for x in TIMELINE)==DURATION*FPS

def run(*args,**kw):
    return subprocess.run([str(a) for a in args],check=True,**kw)

def info(p):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(p)],text=True))

def verify(p,n, audio=False):
    meta=info(p); v=next(s for s in meta["streams"] if s["codec_type"]=="video")
    assert (v["width"],v["height"],v["r_frame_rate"],int(v["nb_frames"]))==(W,H,"24/1",n),meta
    assert abs(float(meta["format"]["duration"])-n/FPS)<.06
    if audio: assert any(s["codec_type"]=="audio" for s in meta["streams"])
    run("ffmpeg","-hide_banner","-loglevel","error","-xerror","-i",p,"-f","null","-")
    return meta

def encoder(path,n):
    return subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo",
        "-pixel_format","rgb24","-video_size",f"{W}x{H}","-framerate",str(FPS),"-i","-",
        "-an","-frames:v",str(n),"-c:v","libx264","-preset","fast","-crf","18","-threads","4",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)

def write_frames(path,n,frame_fn):
    proc=encoder(path,n)
    try:
        for i in range(n): proc.stdin.write(frame_fn(i).tobytes())
    finally:
        proc.stdin.close(); rc=proc.wait()
    if rc: raise RuntimeError(f"Encoder failed: {path}")
    verify(path,n)

def still(src,out,n,z0,z1,anchor):
    # Fit once, then continuous inverse mapping (fractional-pixel crop) for jitter-free motion.
    # Use original artwork, not hallucinated object motion.
    enlarged=ImageOps.fit(Image.open(src).convert("RGB"),(W,H),method=Image.Resampling.LANCZOS)
    ax,ay=anchor
    def frame(i):
        u=i/max(n-1,1); u=u*u*(3-2*u)
        z=z0+(z1-z0)*u
        sx,sy=W/z,H/z
        x=(W-sx)*ax; y=(H-sy)*ay
        return enlarged.transform((W,H),Image.Transform.EXTENT,(x,y,x+sx,y+sy),Image.Resampling.BICUBIC)
    write_frames(out,n,frame)

def motion(src,out,n):
    # Preserve approved motion. Crop only to portrait; no AI interpolation.
    if float(info(src)["format"]["duration"])+.07<n/FPS:
        raise RuntimeError(f"Approved clip {src} shorter than target {n/FPS}s")
    run("ffmpeg","-hide_banner","-loglevel","error","-y","-i",src,"-an",
        "-vf",f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,fps=24",
        "-frames:v",n,"-c:v","libx264","-preset","fast","-crf","18","-threads","4",
        "-pix_fmt","yuv420p","-movflags","+faststart",out)
    verify(out,n)

def brand(out,n,logo=None):
    # No approximation of the official Binance symbol. Use supplied approved logo or clean wordmark.
    def font(size,bold=False):
        for p in [f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
                  f"/usr/share/fonts/truetype/liberation2/LiberationSans-{'Bold' if bold else 'Regular'}.ttf"]:
            if Path(p).exists(): return ImageFont.truetype(p,size)
        return ImageFont.load_default(size=size)
    large=font(122,True); small=font(47,False)
    mark=None
    if logo:
        mark=Image.open(logo).convert("RGBA"); mark.thumbnail((260,260))
    base=Image.new("RGB",(W,H),(8,10,13))
    def frame(i):
        t=i/FPS; a=min(1,t/.5)
        img=base.copy(); d=ImageDraw.Draw(img)
        def text(s,y,f,col):
            box=d.textbbox((0,0),s,font=f); center=(W-(box[2]-box[0]))/2-box[0]
            color=tuple(int((8,10,13)[j]+(col[j]-(8,10,13)[j])*a) for j in range(3))
            d.text((center,y-box[1]),s,font=f,fill=color)
        if mark:
            layer=mark.copy(); layer.putalpha(layer.getchannel("A").point(lambda x:round(x*a)))
            img.paste(layer,((W-layer.width)//2,640),layer)
        text("BINANCE",905 if not mark else 960,large,(240,185,11))
        text("ENTER THE FUTURE.",1060 if not mark else 1115,small,(236,238,242))
        return img
    write_frames(out,n,frame)

def get_score(path):
    if not path.exists():
        request=urllib.request.Request(MUSIC_URL,headers={"User-Agent":"Mozilla/5.0"})
        part=path.with_suffix(".partial")
        with urllib.request.urlopen(request,timeout=60) as src,part.open("wb") as dest:
            shutil.copyfileobj(src,dest)
        if float(info(part)["format"]["duration"]) < MUSIC_START+DURATION:
            raise ValueError("Unexpected music file")
        os.replace(part,path)
    if float(info(path)["format"]["duration"]) < MUSIC_START+DURATION:
        raise ValueError("Music is shorter than selected excerpt")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--keyframes",type=Path,default=V2)
    p.add_argument("--motion",type=Path,required=True,help="Approved scene_03 draft review file")
    p.add_argument("--replace",action="append",default=[],help="Optional approved clip ID=path (01,02,04,05)")
    p.add_argument("--music",type=Path,help="Original Titan MP3; otherwise download from composer")
    p.add_argument("--output",type=Path,default=Path("THE_FIRST_BLOCK_V3_EDITORIAL_REVIEW.mp4"))
    p.add_argument("--logo",type=Path,help="Approved transparent official symbol PNG")
    args=p.parse_args()
    replacements=dict(x.split("=",1) for x in args.replace)
    if not set(replacements)<= {"01","02","04","05"}: raise ValueError("Invalid replacement ID")
    dest=args.output.resolve(); dest.parent.mkdir(parents=True,exist_ok=True)
    stage=dest.parent/"v3_editorial_work";stage.mkdir(exist_ok=True)
    score=args.music.resolve() if args.music else stage/"sb_titan.mp3"
    print("Downloading / verifying licensed orchestral score...",flush=True); get_score(score)
    clips=[]
    for sid,n,z0,z1,anchor in TIMELINE:
        path=stage/f"shot_{sid}.mp4"
        print(f"EDIT {sid} | {n/FPS:.3f}s",flush=True)
        if sid=="03": motion(args.motion,path,n)
        elif sid=="brand": brand(path,n,args.logo)
        elif sid in replacements: motion(Path(replacements[sid]),path,n)
        else: still(args.keyframes/f"scene_{sid}.jpg",path,n,z0,z1,anchor)
        clips.append(path)
    # Identical encoded parameters from all cuts; no crossfade ghosts, clean cut accents.
    concat=stage/"timeline.txt";concat.write_text("".join(f"file '{v.name}'\n" for v in clips))
    tmp=dest.with_name(dest.stem+".partial.mp4")
    # Trim original score, level conservatively, fade ends. No synthetic SFX or TTS.
    run("ffmpeg","-hide_banner","-loglevel","error","-y","-f","concat","-safe","0","-i",concat,
        "-ss",MUSIC_START,"-i",score,"-map","0:v:0","-map","1:a:0","-c:v","copy",
        "-af","volume=-5dB,afade=t=in:st=0:d=0.3,afade=t=out:st=16.5:d=1.5,alimiter=limit=0.89:level=0",
        "-c:a","aac","-b:a","192k","-ar","48000","-t",DURATION,"-movflags","+faststart",tmp)
    verify(tmp,DURATION*FPS,True)
    os.replace(tmp,dest)
    report={"duration":DURATION,"fps":FPS,"size":[W,H],"mode":"editorial review, 2D camera moves + approved I2V",
            "actual_motion_shots":["03",*replacements],"controlled_stills":[x for x in ["01","02","04","05"] if x not in replacements],
            "music_credit":CREDIT,"music_license":"https://creativecommons.org/licenses/by/4.0/","music_source":MUSIC_PAGE,
            "voiceover":False,"logo":"user supplied approved PNG" if args.logo else "brand text only",
            "status":"review only; confirm contest conditions, credit and brand before publishing"}
    dest.with_suffix(".json").write_text(json.dumps(report,indent=2))
    print("VERIFIED EDITORIAL REVIEW:",dest,flush=True);print(CREDIT,flush=True)

if __name__=="__main__": main()
