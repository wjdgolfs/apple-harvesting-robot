"""Segment apples in every decoded video frame and associate visible instances (YOLO venv).

Written by another session on 2026-11-29 in D:\\Apple-harvest-data\\13주차_실험\\움직이는사과 and copied here unchanged, so
the five-model comparison (compare_models.py) can be rerun. Frames are resized to 1280 px on the long side and
predicted at input 640 with the default low-resolution masks. The short line drawn inside each apple is its centre
trail over the last 15 frames, in the outline's colour. Output: <output>.mp4, .csv (one row per detection) and .json.
"""
import argparse
import csv
import json
import subprocess
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


def overlaps(old, new):
    inter = np.maximum(0, np.minimum(old[:, None, 2:], new[None, :, 2:])
                       - np.maximum(old[:, None, :2], new[None, :, :2])).prod(2)
    area_old = (old[:, 2:] - old[:, :2]).prod(1)
    area_new = (new[:, 2:] - new[:, :2]).prod(1)
    return inter / np.maximum(1, area_old[:, None] + area_new - inter)


def associate(tracks, boxes, frame, next_id):
    active = [k for k, v in tracks.items() if frame - v["frame"] <= 6]
    ids = [0] * len(boxes)
    if active and len(boxes):
        previous = np.stack([tracks[k]["box"] + tracks[k]["v"] * (frame-tracks[k]["frame"]) for k in active])
        iou = overlaps(previous, boxes)
        rows, cols = linear_sum_assignment(np.where(iou >= .18, 1-iou, 1000))
        for r, c in zip(rows, cols):
            if iou[r,c] >= .18:
                ids[c] = active[r]
    for i, box in enumerate(boxes):
        k = ids[i]
        if not k:
            k = ids[i] = next_id
            next_id += 1
            tracks[k] = dict(v=np.zeros(4), trail=deque(maxlen=15))
        state = tracks[k]
        if "box" in state:
            velocity = (box - state["box"]) / (frame - state["frame"])
            state["v"] = .55 * state["v"] + .45 * velocity
            if frame-state["frame"] > 1:
                state["trail"].clear()
        state.update(box=box, frame=frame)
        state["trail"].append(tuple(np.rint((box[:2] + box[2:]) / 2).astype(int)))
    return ids, next_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--start",type=float,default=0)
    parser.add_argument("--end",type=float)
    parser.add_argument("--conf",type=float,default=.25)
    parser.add_argument("--device",default="0")
    args=parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    model=YOLO(args.weights)
    apple_classes=[k for k,v in model.names.items() if "apple" in v.lower()]
    if not apple_classes:
        if len(model.names)!=1:
            raise ValueError(f"Select an apple model: {model.names}")
        apple_classes=list(model.names)
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise OSError(args.video)
    fps=cap.get(cv2.CAP_PROP_FPS)
    first=round(args.start*fps)
    stop=round(args.end*fps) if args.end is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    sw,sh=cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    w,h=[2*round(640*v/max(sw,sh)) for v in (sw,sh)]
    out=args.output
    out.parent.mkdir(exist_ok=True, parents=True)
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
         "-s",f"{w}x{h}","-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-preset","fast",
         "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
    tracks, hits, counts, red_counts, next_id = {},Counter(),[],[],1
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc, out.with_suffix(".csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["source_frame_0based","source_time_s","track_id","confidence","x1","y1","x2","y2","image_w","image_h","red_fraction"])
        for n in range(first, stop):
            ok, full=cap.read()
            if not ok:
                break
            frame=cv2.resize(full,(w,h),interpolation=cv2.INTER_AREA)
            p=model.predict(frame,imgsz=640,conf=args.conf,classes=apple_classes,device=args.device,verbose=False)[0]
            boxes=p.boxes.xyxy.cpu().numpy()
            ids,next_id=associate(tracks,boxes,n,next_id)
            counts.append(len(ids))
            mask_view=frame.copy()
            hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            red=((hsv[:,:,0]<=10)|(hsv[:,:,0]>=168))&(hsv[:,:,1]>=55)&(hsv[:,:,2]>=35)
            red_count=0
            for j,(k,box,conf) in enumerate(zip(ids,boxes,p.boxes.conf.tolist())):
                color=(50+(k*47)%170,130+(k*19)%120,35+(k*37)%145)
                fraction=None
                if p.masks is not None:
                    contour=np.rint(p.masks.xy[j]).astype(np.int32)
                    if len(contour)>2:
                        rx,ry,rw,rh=cv2.boundingRect(contour)
                        rx,ry=max(0,rx),max(0,ry)
                        crop=red[ry:ry+rh,rx:rx+rw]
                        region=np.zeros(crop.shape,np.uint8)
                        if region.size:
                            cv2.fillPoly(region,[(contour-[rx,ry]).astype(np.int32)],1)
                            interior=cv2.erode(region,np.ones((3,3),np.uint8)).astype(bool)
                            if interior.any():
                                fraction=float(crop[interior].mean())
                                red_count+=int(fraction>=.5)
                        cv2.fillPoly(mask_view,[contour],color)
                        cv2.polylines(frame,[contour],True,color,2,cv2.LINE_AA)
                x,y=np.rint(box[:2]).astype(int)
                trail=np.array(tracks[k]["trail"],np.int32)
                cv2.polylines(frame,[trail],False,color,2,cv2.LINE_AA)
                cv2.rectangle(frame,(x,max(0,y-22)),(x+65,max(22,y)),(24,34,27),-1)
                cv2.putText(frame,f"ID {k}",(x+3,max(16,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
                hits[k]+=1
                writer.writerow([n,round(n/fps,3),k,round(conf,3),*np.round(box,1),w,h,round(fraction,4) if fraction is not None else ""])
            red_counts.append(red_count)
            frame=cv2.addWeighted(frame,.82,mask_view,.18,0)
            cv2.rectangle(frame,(0,0),(440,35),(17,32,24),-1)
            cv2.putText(frame,f"{n/fps:05.2f}s   |   {len(ids)} detected   |   {red_count} red",(12,24),cv2.FONT_HERSHEY_SIMPLEX,.61,(229,246,233),1,cv2.LINE_AA)
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait() or not counts:
            raise RuntimeError("Could not encode decoded frames")
    cap.release()
    summary=dict(video=args.video.name,weights=args.weights.name,fps=fps,source_start_frame=first,frames=len(counts),
                 detected_frames=int(np.count_nonzero(counts)),detections=sum(counts),median_per_frame=float(np.median(counts)),
                 track_ids=len(hits),longest_observed_frames=max(hits.values(),default=0),
                 median_red_per_frame=float(np.median(red_counts)),min_red_per_frame=min(red_counts),max_red_per_frame=max(red_counts),
                 confidence=args.conf, input_size=640, annotations="Red = at least half of eroded mask has red hue. No full-video ground truth; IDs are track fragments.")
    out.with_suffix(".json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(summary)


if __name__=="__main__":
    main()
