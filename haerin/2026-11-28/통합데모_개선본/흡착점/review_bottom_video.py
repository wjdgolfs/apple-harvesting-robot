"""Extract fixed RGB corridor review views using the same geometry as the integrated renderer."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from bottom_approach import plan_all_rgb
from bottom_video_gate import lane_features
from video_model import HERE, crop_mask, rows_by_frame


def extract(root):
    week = root/"13주차_실험"
    work,post = week/"검출재학습", week/"과수원_후처리"
    groups = defaultdict(lambda:defaultdict(list))
    for line in (HERE/"view_labels.jsonl").read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        if r["split"]=="train":
            groups[r["clip"]][r["frame"]].append(r["track"])
    for clip,frames in groups.items():
        path=week/"근접영상_결과/v3_640"/(clip+".jsonl")
        tracks=rows_by_frame(path)
        meta=json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8-sig"))
        cap=cv2.VideoCapture(str(week/"근접영상"/(clip+".mp4")))
        try:
            for k,selected in frames.items():
                cap.set(cv2.CAP_PROP_POS_FRAMES,k)
                ok,frame=cap.read()
                if not ok: raise ValueError((clip,k))
                frame=cv2.resize(frame,(meta["width"],meta["height"]),interpolation=cv2.INTER_AREA)
                rows=tracks[k]
                yield "train",clip,k,frame,[r["track"] for r in rows],[
                    crop_mask(r["contours"],frame.shape) for r in rows],[None]*len(rows),selected
        finally:
            cap.release()
    groups=defaultdict(lambda:defaultdict(list))
    with (post/"사과별_지름_예상무게_영상.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            groups[r["source"]][int(r["frame"])].append(r)
    for clip,frames in sorted(groups.items()):
        sam=json.loads((post/"cache"/f"sam_outlines_{clip}.json").read_text(encoding="utf-8"))
        n=max(frames)+1
        chosen=(71,235) if clip=="friend_t1" else (int(n*.22),int(n*.71))
        seen=set()
        for k in chosen:
            rows=frames[k]
            ids=[int(r["id"]) for r in rows]
            frame=cv2.imdecode(np.fromfile(work/"frames"/clip/f"{k:04d}.png",np.uint8),cv2.IMREAD_COLOR)
            # Score reviewed SAM contours only. The video renderer can also use fallback contours.
            if any(f"{clip}/{k}/{i}" not in sam for i in ids):continue
            regions=[crop_mask(sam[f"{clip}/{k}/{i}"],frame.shape) for i in ids]
            selected=[i for i in ids if i not in seen]
            seen.update(selected)
            yield "test",clip,k,frame,ids,regions,[float(r["diameter_mm"]) for r in rows],selected


def review(root,out):
    cv2.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=True)
    records,tiles=[],[]
    def flush():
        while len(tiles)%5:tiles.append(np.zeros_like(tiles[0]))
        page=np.vstack([np.hstack(tiles[j:j+5]) for j in range(0,len(tiles),5)])
        cv2.imencode(".jpg",page,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tofile(out/f"bottom-{len(records):03d}.jpg")
        tiles.clear()
    for split,clip,k,frame,ids,regions,diameters,selected in extract(root):
        plans=plan_all_rgb(regions,frame.shape[:2],diameters)
        for i,(tid,plan) in enumerate(zip(ids,plans)):
            if tid not in selected or not plan or not plan.get("corridor"):continue
            vector=lane_features(frame,plan)
            if vector is None:continue
            x,y,r,b=plan["corridor"]["box_px"]
            # Include the full target and corridor; corners identify the corridor being labeled.
            cx,cy,radius=plan["circle_px"]
            extent=max(12,r-x+radius,b-cy+radius)*1.12
            left=cx-extent/2
            top=(cy-radius+b)/2-extent/2
            scale=185/extent
            affine=np.array([[scale,0,-left*scale],[0,scale,-top*scale]])
            tile=cv2.warpAffine(frame,affine,(185,185),borderValue=(30,30,30))
            for px,py,sx,sy in ((x,y,1,1),(r,y,-1,1),(x,b,1,-1),(r,b,-1,-1)):
                p=round((px-left)*scale),round((py-top)*scale)
                cv2.line(tile,p,(p[0]+6*sx,p[1]),(255,255,50),1)
                cv2.line(tile,p,(p[0],p[1]+6*sy),(255,255,50),1)
            rec=dict(split=split,clip=clip,frame=k,track=tid,geometry=plan["status"],features=vector.tolist())
            records.append(rec)
            cv2.putText(tile,str(len(records)),(3,18),0,.56,(0,0,0),3)
            cv2.putText(tile,str(len(records)),(3,18),0,.56,(255,255,255),1)
            tiles.append(tile)
            if len(tiles)==25:flush()
    if tiles:flush()
    (out/"samples.json").write_text(json.dumps(records),encoding="utf-8")
    print(len(records),sum(r["split"]=="train" for r in records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=Path("D:/Apple-harvest-data"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    review(args.data_root,args.out)
