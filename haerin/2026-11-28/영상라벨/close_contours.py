"""Use detector prompts on enlarged RGB crops, without looking up annotation masks."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"검출재학습"
WEIGHTS = Path("C:/apple-harvest-vision/haerin/2026-11-28/weights/sam2.1_b.pt")


def run():
    accepted=defaultdict(set)
    with (HERE/"사과별_지름_예상무게.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["method"]=="RGB_Fuji_appearance":
                accepted[row["source"]].add((int(row["frame"]),int(row["id"])))
    model=SAM(str(WEIGHTS))
    for name,include in accepted.items():
        frames=defaultdict(list)
        for line in (DATA/"preds/v4s"/f"{name}.jsonl").read_text().splitlines():
            p=json.loads(line)
            x,y,r,b=p["box"]
            if (p["frame"],p["track"]) in include and min(r-x,b-y)>=90:
                frames[p["frame"]].append(p)
        outlines={}
        for k,ps in frames.items():
            bgr=cv2.imdecode(np.fromfile(DATA/"frames"/name/f"{k:04d}.png",np.uint8),1)
            h,w=bgr.shape[:2]
            boxes=np.array([p["box"] for p in ps])
            margin=np.maximum(18,(boxes[:,2:]-boxes[:,:2])*.15)
            origin=np.maximum(0,np.floor((boxes[:,:2]-margin).min(axis=0)).astype(int))
            end=np.minimum([w,h],np.ceil((boxes[:,2:]+margin).max(axis=0)).astype(int))
            crop=bgr[origin[1]:end[1],origin[0]:end[0]]
            prompts=(boxes-np.tile(origin,2)).tolist()
            pred=model.predict(crop,bboxes=prompts,device=0,verbose=False,save=False)[0]
            if pred.masks is None:
                continue
            for p,mask in zip(ps,pred.masks.data.cpu().numpy()):
                cand=cv2.resize(mask.astype(np.uint8),(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_NEAREST)
                # Discard a prompt which switched to a neighbouring leaf or fruit.
                prior=np.zeros_like(cand)
                for c in p["contours"]:
                    cv2.fillPoly(prior,[np.asarray(c,np.int32)-origin],1)
                if (prior&cand).sum()<.72*(prior|cand).sum():
                    continue
                cs,_=cv2.findContours(cand,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contours=[(c.reshape(-1,2)+origin).tolist() for c in cs if cv2.contourArea(c)>=8]
                if contours:
                    outlines[f"{k}/{p['track']}"]=contours
        (HERE/"cache"/f"close_detail_{name}.json").write_text(json.dumps(outlines),encoding="utf-8")
        print(name,len(outlines),flush=True)


if __name__=="__main__":
    run()
