"""Project FRESH stem-axis annotations and prepare RGB apple crops for contact localization."""
from pathlib import Path
import argparse
import csv
import json

import cv2
import numpy as np


SIDE = 128


def crop_window(box):
    x0,y0,x1,y1 = box
    side = 1.25 * max(x1-x0,y1-y0)
    return (x0+x1-side)/2,(y0+y1-side)/2,side


def apple_crop(frame, box):
    x,y,s = crop_window(box)
    matrix = np.array([[s/SIDE,0,x+s/(2*SIDE)-.5],[0,s/SIDE,y+s/(2*SIDE)-.5]])
    return cv2.warpAffine(frame,matrix,(SIDE,SIDE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def project(point,K):
    x,y,z = point
    h = K @ [x,-y,-z]
    return h[:2]/h[2]


def label_rows(root):
    splits = {}
    for split in ("train","val","test"):
        for k in (root/f"{split}_data_idx.txt").read_text().split():
            if int(k) in splits:
                raise ValueError(f"Duplicate split entry {k}")
            splits[int(k)] = split
    for k,split in sorted(splits.items()):
        name = f"{k:06d}"
        path = root/"label"/(name+".txt")
        calib = (root/"calib"/(name+".txt")).read_text().splitlines()
        rt = np.fromstring(calib[0],sep=" ").reshape(3,3,order="F")
        if not np.allclose(rt,np.eye(3)):
            raise ValueError("Unexpected nonidentity FRESH extrinsic")
        K = np.fromstring(calib[1],sep=" ").reshape(3,3,order="F")
        for j,line in enumerate(path.read_text().splitlines()):
            parts = line.split()
            if not parts or parts[0]=="ignore":continue
            if parts[0]!="apple" or len(parts)!=15: raise ValueError((name,line))
            xmin,xmax,ymin,ymax,X,Y,Z,diameter,_,_,roll,pitch,yaw,iou = map(float,parts[1:])
            if xmax<=xmin or ymax<=ymin or Z>=0 or diameter<=0:continue
            c=np.array([X,Y,Z])
            stem=np.array([np.cos(yaw)*np.cos(pitch),np.sin(yaw)*np.cos(pitch),-np.sin(pitch)])
            center=project(c,K)
            endpoint=c-stem*diameter/2
            xy=project(endpoint,K)
            facing=float(np.dot(stem,endpoint)/np.linalg.norm(endpoint))
            x,y,s=crop_window((xmin,ymin,xmax,ymax))
            u,v=(xy-np.array([x,y]))/s
            yield dict(id=name+"_"+str(j),image=name,split=split,x0=xmin,y0=ymin,x1=xmax,y1=ymax,
                       u=u,v=v,facing=facing,iou=iou,center_error=float(np.linalg.norm(
                           center-[(xmin+xmax)/2,(ymin+ymax)/2])/s))


def prepare(root):
    out=root/"contact_crops"
    out.mkdir(exist_ok=True)
    rows=list(label_rows(root))
    cv2.setNumThreads(2)
    last,frame=None,None
    for row in rows:
        dst=out/(row["id"]+".jpg")
        if dst.is_file():continue
        if last!=row["image"]:
            last=row["image"]
            src=root/"image"/(last+".jpg")
            frame=cv2.imdecode(np.fromfile(src,np.uint8),cv2.IMREAD_COLOR)
            if frame is None:raise ValueError(src)
        crop=apple_crop(frame,[row[k] for k in ("x0","y0","x1","y1")])
        cv2.imencode(".jpg",crop,[cv2.IMWRITE_JPEG_QUALITY,95])[1].tofile(dst)
    with (root/"contact_crops.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def review_crops(data_root, label_file):
    rows = [json.loads(line) for line in label_file.read_text(encoding="utf-8").splitlines()]
    images = []
    for r in rows:
        if r["source"] == "FRESH":
            path = data_root / "FRESH/contact_crops" / (r["id"] + ".jpg")
        elif "image" in r:
            path = data_root / r["image"]
        else:
            clip, frame, _ = r["id"].split("/")
            path = data_root / "13주차_실험/검출재학습/frames" / clip / f"{int(frame):04d}.png"
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(path)
        images.append(apple_crop(image, r["box"]) if "box" in r else image)
    return rows, images


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    prepare(p.parse_args().root)
