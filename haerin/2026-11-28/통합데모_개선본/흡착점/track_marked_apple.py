"""Compare the vertical bottom estimate with the user-indicated feature on the same tracked apple."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bottom_approach import plan
from video_model import crop_mask


def normalize(frame, region):
    (x,y),mask = region
    h,w = mask.shape
    crop=frame[y:y+h,x:x+w]
    return cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(128,128)), np.array([x,y]), np.array([w,h])


def lock_point(frame,region,template,reference):
    normalized,origin,size=normalize(frame,region)
    half=template.shape[0]//2
    lo=np.maximum(reference-29,0)
    hi=np.minimum(reference+30,128)
    roi=normalized[lo[1]:hi[1],lo[0]:hi[0]]
    matches=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,best=cv2.minMaxLoc(matches)
    uv=lo+np.array(best)+half
    offset=np.clip(np.rint((uv+.5)*size/128-.5).astype(int),0,size-1)
    if score<.68 or not region[1][offset[1],offset[0]]:
        return None,score
    return (origin+offset).tolist(),score


def marker(tile, center, color):
    p=tuple(np.rint(center).astype(int))
    for radius,thickness,tone in [(13,5,(25,25,25)),(13,3,color),(2,-1,color)]:
        cv2.circle(tile,p,radius,tone,thickness,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=Path("D:/Apple-harvest-data"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    week=args.data_root/"13주차_실험"
    raw=week/"검출재학습/segments/friend_t1_hq.mp4"
    cache=week/"과수원_후처리/cache/sam_outlines_friend_t1.json"
    annotations=json.loads(cache.read_text(encoding="utf-8"))
    frames={}
    for key,contours in annotations.items():
        _,k,tid=key.split("/")
        frames.setdefault(int(k),{})[int(tid)]=contours
    cap=cv2.VideoCapture(str(raw))
    fps=cap.get(cv2.CAP_PROP_FPS)
    seed_k,tid,first=235,1,145
    seed_xy=np.array([807,315])
    cap.set(cv2.CAP_PROP_POS_FRAMES,seed_k)
    ok,seed=cap.read()
    if not ok:raise ValueError("Reference frame unavailable")
    region=crop_mask(frames[seed_k][tid],seed.shape)
    patch,origin,size=normalize(seed,region)
    u,v=np.rint((seed_xy-origin+.5)*128/size-.5).astype(int)
    template=patch[v-12:v+13,u-12:u+13].copy()
    white=(234,240,236)
    panel=360
    canvas_w,canvas_h=panel*2+36,468
    base=Image.new("RGB",(canvas_w,canvas_h),(22,31,34))
    pen=ImageDraw.Draw(base)
    try:
        font=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",21)
        small=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",16)
        labels=("기존 계산 · 화면 아래 끝","표시한 오목부 · 컵 중심","팀 촬영 영상   |   같은 사과와 같은 프레임")
    except OSError:
        font=small=ImageFont.load_default()
        labels=("Vertical bottom estimate","Marked dimple / cup center","Team footage / same apple and frame")
    pen.text((12,12),labels[0],fill=(110,227,247),font=font)
    pen.text((panel+24,12),labels[1],fill=(255,135,123),font=font)
    pen.text((12,425),labels[2],fill=white,font=small)
    out=args.out
    out.parent.mkdir(parents=True,exist_ok=True)
    partial=out.with_suffix(".partial.mp4")
    cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{canvas_w}x{canvas_h}",
         "-r",str(fps),"-i","-","-an","-c:v","libx264","-preset","fast","-crf","17","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(partial)]
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    rows=[]
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
            for k in range(first,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
                ok,frame=cap.read()
                if not ok:raise ValueError(f"Cannot decode frame {k}")
                regions={i:crop_mask(cs,frame.shape) for i,cs in frames[k].items()}
                fruit=regions.get(tid)
                if fruit is None:raise ValueError(f"Missing selected track {k}:{tid}")
                old=plan(fruit,[r for i,r in regions.items() if i!=tid and r is not None],frame.shape[:2])["xy_px"]
                new,score=lock_point(frame,fruit,template,np.array([u,v]))
                (x,y),mask=fruit
                h,w=mask.shape
                side=max(h,w)*1.55
                center=np.array([x+w/2,y+h/2])
                scale=panel/side
                transform=np.array([[scale,0,panel/2-center[0]*scale],[0,scale,panel/2-center[1]*scale]])
                tile=cv2.warpAffine(frame,transform,(panel,panel),borderMode=cv2.BORDER_REPLICATE)
                canvas=cv2.cvtColor(np.asarray(base),cv2.COLOR_RGB2BGR)
                for bx,xy,color in [(12,old,(245,220,67)),(panel+24,new,(70,67,252))]:
                    view=tile.copy()
                    if xy is not None:
                        marker(view,(np.array(xy)-center)*scale+panel/2,color)
                    canvas[50:50+panel,bx:bx+panel]=view
                cv2.putText(canvas,f"{k/fps:.2f} s",(canvas_w-100,447),0,.64,(217,228,224),1,cv2.LINE_AA)
                writer.stdin.write(canvas.tobytes())
                rows.append(dict(source_frame=k,source_time_s=k/fps,apple_id=tid,marked_xy_px=new,
                                 vertical_estimate_px=old,template_score=round(score,4)))
                if k==seed_k:cv2.imencode(".jpg",canvas)[1].tofile(out.with_suffix(".jpg"))
            writer.stdin.close()
            if writer.wait():raise RuntimeError("Encoding failed")
        partial.replace(out)
    finally:
        cap.release()
        partial.unlink(missing_ok=True)
    out.with_suffix(".json").write_text(json.dumps(dict(source=raw.name,source_size=[seed.shape[1],seed.shape[0]],
        seed_frame=seed_k,seed_xy_px=seed_xy.tolist(),frames=rows),indent=2),encoding="utf-8")
    print(len(rows),sum(r["marked_xy_px"] is not None for r in rows),min(r["template_score"] for r in rows),
          next(r for r in rows if r["source_frame"]==seed_k))


if __name__=="__main__":
    main()
