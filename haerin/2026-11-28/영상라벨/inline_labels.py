"""Render the existing per-fruit CSV values beside their corresponding contours."""
import csv
from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from orchard_demo import OUT, TEAM, TEST, WORK, font, load, prepare, records
from refine_foreground import image_at, refine
from render_demo import PALETTE, encoder
from size_video import ROOT, decode_rle

WIDTH, HEIGHT = 1280, 720
FOOT = 38
INK = (23, 34, 30)
WHITE = (247, 249, 244)
TAG = font(16)
NOTE = font(16)


@lru_cache(maxsize=1024)
def label_width(text):
    return int(np.ceil(TAG.getlength(text))) + 18


def placement(bounds, width, height, occupied, foreground, previous):
    x,y,w,h = bounds
    cx,cy = x+w/2,y+h/2
    gap = 6
    options = [(x+w+gap,cy-height/2),(x-width-gap,cy-height/2),
               (cx-width/2,y-height-gap),(cx-width/2,y+h+gap),
               (x+w+gap,y-height-gap),(x-width-gap,y-height-gap),
               (x+w+gap,y+h+gap),(x-width-gap,y+h+gap)]
    if previous is not None:
        options.insert(0,(cx+previous[0],cy+previous[1]))
    def clip(pos):
        return (max(2,min(WIDTH-width-2,round(pos[0]))),
                max(2,min(HEIGHT-height-2,round(pos[1]))))
    def cost(pos):
        l,t = pos
        r,b = l+width,t+height
        overlap=sum(max(0,min(r+2,rr)-max(l-2,ll))*max(0,min(b+2,bb)-max(t-2,tt))
                    for ll,tt,rr,bb in occupied)
        cover=int(foreground[b,r]-foreground[t,r]-foreground[b,l]+foreground[t,l])
        dx=max(x-r,l-x-w,0)
        dy=max(y-b,t-y-h,0)
        movement=0 if previous is None else min(90,abs(l-cx-previous[0])+abs(t-cy-previous[1]))
        return overlap, 3*cover + np.hypot(dx,dy) + .25*movement
    candidates=[clip(p) for p in options]
    best=min(candidates,key=cost)
    if cost(best)[0]>0:
        # Include free gaps immediately above and below obstructing labels.
        for l,t,r,b in occupied:
            candidates.extend(clip((xx,yy)) for xx in (l,r+3,l-width-3) for yy in (t-height-3,b+3))
        best=min(candidates,key=cost)
    return best


def draw(rgb,items,previous,footer,credit):
    mask=np.zeros((HEIGHT,WIDTH),np.uint8)
    for row,cs in items:
        for c in cs:
            cv2.fillPoly(mask,[c],1)
        cv2.polylines(rgb,cs,True,PALETTE[row["ripeness"]],2,cv2.LINE_AA)
    integral=cv2.integral(mask)
    boxes=[]
    tags=[]
    offsets={}
    for row,cs in sorted(items,key=lambda item:int(item[0]["id"])):
        text=f"{row['ripeness']} · {float(row['diameter_mm']):.0f} mm · {float(row['weight_g']):.0f} g"
        if row["extrapolated"]=="True":
            text+="*"
        w,h=label_width(text),25
        points=np.concatenate(cs).reshape(-1,2)
        x,y,bw,bh=cv2.boundingRect(points)
        l,t=placement((x,y,bw,bh),w,h,boxes,integral,previous.get(row["id"]))
        boxes.append((l,t,l+w,t+h))
        offsets[row["id"]]=(l-x-bw/2,t-y-bh/2)
        edge=np.clip(points,(l,t),(l+w,t+h))
        nearest=np.square(points-edge).sum(axis=1).argmin()
        col=PALETTE[row["ripeness"]]
        cv2.line(rgb,tuple(points[nearest]),tuple(edge[nearest]),INK,3,cv2.LINE_AA)
        cv2.line(rgb,tuple(points[nearest]),tuple(edge[nearest]),col,1,cv2.LINE_AA)
        tags.append((text,l,t,w,h,col))
    canvas=Image.new("RGB",(WIDTH,HEIGHT+FOOT),INK)
    canvas.paste(Image.fromarray(rgb),(0,0))
    d=ImageDraw.Draw(canvas)
    for text,l,t,w,h,col in tags:
        d.rounded_rectangle((l,t,l+w,t+h),radius=5,fill=INK)
        d.rounded_rectangle((l+3,t+4,l+5,t+h-4),radius=1,fill=col)
        d.text((l+10,t+h/2),text,font=TAG,fill=WHITE,anchor="lm")
    d.text((15,HEIGHT+FOOT/2),footer,font=NOTE,fill=WHITE,anchor="lm")
    d.text((WIDTH-15,HEIGHT+FOOT/2),credit,font=NOTE,fill=(197,212,204),anchor="rm")
    return canvas,offsets


def main():
    values=defaultdict(list)
    with (OUT/"사과별_지름_예상무게.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            values[row["source"],int(row["frame"])].append(row)
    drawn=0
    with encoder("사과옆_익음도_지름_무게.mp4",WIDTH,HEIGHT+FOOT) as stream:
        for name in TEST:
            frames=prepare(records(name,"v4s"))
            meta=load(WORK/"segments"/f"{name}.json")
            n,fps=meta["frames"],meta["fps"]
            repeats=np.bincount(np.minimum(n-1,np.floor(np.arange(round(n*30/fps))*fps/30+1e-7).astype(int)),minlength=n)
            previous={}
            for k in range(n):
                bgr=image_at(name,k)
                tracks={p["track"]:p for p in frames[k]}
                items=[(row,refine(bgr,tracks[int(row["id"])]["smooth"])) for row in values[name,k]]
                canvas,previous=draw(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),items,previous,
                    "RGB · 후지 기준 추정   |   익음도 · 지름 · 예상 무게   |   * 무게식 범위 밖",f"Pixabay {name.split('_')[0]}")
                drawn+=len(items)
                if name==TEST[0] and k==n//2:
                    canvas.save(OUT/"사과옆_라벨_예시.jpg",quality=93)
                stream.write(canvas.tobytes()*int(repeats[k]))
        folder=TEAM/"검출재학습"
        for stem in ("_MG_2669_18","_MG_2756_08"):
            res=load(folder/"데모_v4s"/f"{stem}_결과.json")
            path=next(p for s in ("test","val","train") if (p:=ROOT/"ripeness"/s/"images"/res["image"]).exists())
            with Image.open(path) as im:
                im=im.convert("RGB")
                w,h=im.size
                scale=min(WIDTH/w,HEIGHT/h)
                tw,th=round(w*scale),round(h*scale)
                ox,oy=(WIDTH-tw)//2,(HEIGHT-th)//2
                rgb=np.full((HEIGHT,WIDTH,3),INK,np.uint8)
                rgb[oy:oy+th,ox:ox+tw]=np.array(im.resize((tw,th),Image.Resampling.LANCZOS))
            raw=load(folder/"지름/검출마스크_5장_v4s/raw"/f"{stem}.json")
            masks={str(r["id"]):r["segmentation"] for r in raw["instances"]}
            lookup={str(r["number"]):str(r["id"]) for r in res["apples"]}
            items=[]
            for row in values[stem,0]:
                m=decode_rle(masks[lookup[row["id"]]],(h,w)).astype(np.uint8)
                cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                items.append((row,[np.rint(c.reshape(-1,2)*scale+[ox,oy]).astype(np.int32) for c in cs]))
            canvas,_=draw(rgb,items,{},"RGB-D · 깊이 기반 지름과 예상 무게   |   * 무게식 범위 밖","AmodalAppleSize_RGB-D · Gené-Mola 외 · CC BY 4.0")
            drawn+=len(items)
            payload=canvas.tobytes()
            for _ in range(90):
                stream.write(payload)
    assert drawn==sum(map(len,values.values()))
    print(f"Rendered {drawn} source observations.")


if __name__=="__main__":
    main()
