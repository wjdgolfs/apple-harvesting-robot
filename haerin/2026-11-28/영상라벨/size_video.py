"""Render orchard RGB estimates and metric RGB-D examples with their provenance."""
import csv
import importlib.util
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from orchard_demo import OUT, WORK, TEAM, TEST, VAL, SCENES, count, font, load, matches, metrics, save
from refine_foreground import corroborate, detail_map, detail_score, image_at, local_mask, process, refine
from render_demo import MODEL_DIR, PALETTE, color_labels, encoder
from rgb_size_reference import BASE, fit_reference, shape

ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT/"통합데모_개선본"))
from detection_input import decode_rle

WGT = load(BASE/"무게추정/results/metrics.json")
POWER = WGT["formula_all_60"]["power"]
DOMAIN = WGT["measurement"]["diameter_range_mm"]
BG = (18,34,29)
ACCENT = (177,232,195)
WHITE = (245,247,240)
MUTED = (192,209,198)
F = {n:font(n) for n in (15,18,20,23,28,30)}


def weight(d):
    return POWER["a"]*d**POWER["b"]


def pair_boxes(ps, refs):
    if not ps or not refs:
        return {}
    a = np.asarray([p["box"] for p in ps])[:,None,:]
    b = np.asarray(refs)[None,:,:]
    overlap = np.maximum(0,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2])).prod(axis=2)
    iou = overlap/np.maximum(1,(a[:,:,2:]-a[:,:,:2]).prod(axis=2)+(b[:,:,2:]-b[:,:,:2]).prod(axis=2)-overlap)
    pi,ri = linear_sum_assignment(-iou)
    return {i:float(iou[i,j]) for i,j in zip(pi,ri) if iou[i,j]>=.65}


def recover(frames, selected, refs, name, floor, features):
    previous = {}
    for k,ps in sorted(frames.items()):
        base = set(selected.get(k,[]))
        supported = pair_boxes(ps,refs[k])
        bgr, detail = None,None
        for i,agreement in supported.items():
            p = ps[i]
            seen = previous.get(p["track"],-10)
            previous[p["track"]] = k
            if i in base or not p["smooth"] or (seen<k-2 and agreement<.80):
                continue
            if bgr is None:
                bgr = image_at(name,k)
                detail = detail_map(bgr)
            if detail_score(p["smooth"],detail)<floor:
                continue
            p["refined"] = refine(bgr,p["smooth"])
            if features:
                (x,y),m = local_mask(p["refined"],bgr.shape,0)
                p["features"] = features(bgr[y:y+m.shape[0],x:x+m.shape[1]][m>0,::-1])
            base.add(i)
        selected[k]=sorted(base)
    return selected


def panel(photo,title,mode,scene_rows,notes):
    canvas = Image.new("RGB",(1440,794),BG)
    canvas.paste(photo,(0,58))
    d = ImageDraw.Draw(canvas)
    d.text((20,9),title,font=F[28],fill=WHITE)
    d.text((1100,16),mode,font=F[20],fill=ACCENT)
    d.text((984,81),"사과별 지름과 예상 무게",font=F[28],fill=WHITE)
    d.text((984,136),"번호",font=F[18],fill=MUTED)
    d.text((1094,136),"지름",font=F[18],fill=MUTED)
    d.text((1230,136),"예상 무게",font=F[18],fill=MUTED)
    for i,r in enumerate(scene_rows[:8]):
        y = 175+i*46
        d.line((984,y-6,1417,y-6),fill=(60,79,69))
        d.text((984,y),f"#{r['id']}",font=F[23],fill=PALETTE[r["ripeness"]])
        d.text((1094,y),f"{r['diameter_mm']:.0f} mm",font=F[23],fill=WHITE)
        star = "*" if r["extrapolated"] else ""
        d.text((1230,y),f"{r['weight_g']:.0f} g{star}",font=F[23],fill=WHITE)
    label = f"표시 {len(scene_rows)}개"
    if len(scene_rows)>8:
        label += "  ·  표는 화면에서 가장 큰 8개"
    d.text((984,570),label,font=F[18],fill=ACCENT)
    for i,line in enumerate(notes):
        d.text((22,621+i*39),line,font=F[20],fill=WHITE if i==0 else MUTED)
    return canvas


def overlay(rgb, items, scale):
    img = cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    for row,cs in items:
        cc = [np.rint(c*scale).astype(np.int32) for c in cs]
        cv2.polylines(img,cc,True,PALETTE[row["ripeness"]],2,cv2.LINE_AA)
    result = Image.fromarray(img)
    d = ImageDraw.Draw(result)
    for row,cs in items:
        x,y,w,h = cv2.boundingRect(np.concatenate(cs))
        x = int(np.clip((x+.5*w)*scale-14,0,result.width-52))
        y = int(np.clip((y+.35*h)*scale-10,0,result.height-24))
        text = f"#{row['id']}"
        d.rounded_rectangle((x,y,x+d.textlength(text,font=F[15])+10,y+22),4,fill=BG)
        d.text((x+5,y),text,font=F[15],fill=PALETTE[row["ripeness"]])
    return result


def rgb_scene(stream,name,frames,selected,reference,export):
    model,report = reference
    meta = load(WORK/"segments"/f"{name}.json")
    keys = [(k,i) for k,ids in selected.items() for i in ids]
    decisions = color_labels(frames,selected)
    samples = []
    for k,i in keys:
        p = frames[k][i]
        _,m = local_mask(p["refined"],(meta["height"],meta["width"]),0)
        h,w=m.shape
        samples.append(list(p["features"])+shape(w,h,int(m.sum())))
    pred = model.predict(samples) if samples and report["selected"]=="shape_colour" else [report["median_mm"]]*len(keys)
    estimates = dict(zip(keys,pred))
    past = defaultdict(lambda:deque(maxlen=7))
    n,fps=meta["frames"],meta["fps"]
    repeats=np.bincount(np.minimum(n-1,np.floor(np.arange(round(n*30/fps))*fps/30+1e-7).astype(int)),minlength=n)
    for k in range(n):
        items=[]
        for i in selected.get(k,[]):
            p=frames[k][i]
            with_id=past[p["track"]]
            with_id.append((k,estimates[k,i]))
            diameter=float(np.median([v for f,v in with_id if f>=k-6]))
            lo=max(1,diameter-report["val_band_mm"])
            hi=diameter+report["val_band_mm"]
            row=dict(source=name,frame=k,id=p["track"],method="RGB_Fuji_appearance",ripeness=decisions[k,i],
                     diameter_mm=diameter,diameter_low=lo,diameter_high=hi,weight_g=weight(diameter),
                     weight_from_low_d=weight(lo),weight_from_high_d=weight(hi),extrapolated=not DOMAIN[0]<=diameter<=DOMAIN[1])
            items.append((row,p["refined"]))
            export.append(row)
        items.sort(key=lambda z:sum(cv2.contourArea(c) for c in z[1]),reverse=True)
        img=overlay(cv2.cvtColor(image_at(name,k),cv2.COLOR_BGR2RGB),items,.75)
        result=panel(img,SCENES[TEST.index(name)],"RGB 영상  ·  후지 기준 참고 추정",[r for r,_ in items],
            ["깊이가 없는 영상  |  사과의 색·모양을 후지 학습 자료와 비교한 참고값입니다.",
             f"지름 오차 참고폭 ±{report['val_band_mm']:.0f} mm는 같은 후지 자료에서 구했습니다. 이 영상의 품종·촬영 조건에서는 오차가 더 클 수 있습니다.",
             "무게는 지름을 후지 무게식에 넣은 값입니다.  * 는 무게식을 맞춘 지름 범위(59~93 mm)를 벗어난 경우입니다.",
             f"Pixabay {name.split('_')[0]}   ·   {meta['start_s']+k/fps:.1f}초   |   번호 색상은 익음도 추정   ·   빨강 익음 / 초록 미숙 / 노랑 보류"])
        if name==TEST[0] and k==n//2:
            result.save(OUT/"RGB_지름무게_예시.jpg",quality=91)
        stream.write(result.tobytes()*int(repeats[k]))


def rgbd_examples(stream,export):
    folder=TEAM/"검출재학습"
    for stem in ("_MG_2669_18","_MG_2756_08"):
        res=load(folder/"데모_v4s"/f"{stem}_결과.json")
        image=next(ROOT/"ripeness"/s/"images"/res["image"] for s in ("test","val","train") if (ROOT/"ripeness"/s/"images"/res["image"]).exists())
        rgb=np.asarray(Image.open(image).convert("RGB"))
        raw=load(folder/"지름/검출마스크_5장_v4s/raw"/f"{stem}.json")
        masks={str(r["id"]):r["segmentation"] for r in raw["instances"]}
        items=[]
        for p in res["apples"]:
            if p["diameter_mm"] is None:
                continue
            d=p["diameter_mm"]
            assert np.isclose(p["weight_g"],weight(d))
            row=dict(source=stem,frame=0,id=p["number"],method="RGBD_depth_focal",ripeness={"ripe":"익음","unripe":"미숙","hold":"보류"}[p["ripeness"]],
                     diameter_mm=d,diameter_low=max(1,d-p["diameter_range_mm"]),diameter_high=d+p["diameter_range_mm"],
                     weight_g=p["weight_g"],weight_from_low_d=p["weight_range_g"][0],weight_from_high_d=p["weight_range_g"][1],
                     extrapolated=not DOMAIN[0]<=d<=DOMAIN[1])
            m=decode_rle(masks[str(p["id"])],rgb.shape[:2]).astype(np.uint8)
            cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            items.append((row,[c.reshape(-1,2) for c in cs]))
            export.append(row)
        tile=overlay(rgb,items,540/rgb.shape[0])
        field=Image.new("RGB",(960,540),(27,42,35))
        field.paste(tile,((960-tile.width)//2,0))
        items.sort(key=lambda z:sum(cv2.contourArea(c) for c in z[1]),reverse=True)
        result=panel(field,"깊이로 지름을 계산한 과수원 사과","RGB-D 사진  ·  거리 기반 추정",[r for r,_ in items],
            ["RGB-D 정지 사진  |  같은 위치에서 얻은 검출 윤곽과 깊이, 카메라 초점거리로 지름을 계산했습니다.",
             "무게는 후지 사과 60개로 맞춘 식의 예상값입니다. * 는 무게식의 지름 범위를 벗어난 경우입니다.",
             "개별 사과의 지름 오차 참고폭과 이를 무게로 환산한 범위는 결과 CSV에 기록했습니다.",
             f"AmodalAppleSize_RGB-D · Gené-Mola 외 · CC BY 4.0  |  {stem}"])
        if stem=="_MG_2669_18":
            result.save(OUT/"RGBD_지름무게_예시.jpg",quality=91)
        payload=result.tobytes()
        for _ in range(90):
            stream.write(payload)


def main():
    ref=fit_reference()
    floor=load(OUT/"foreground_confirmed_results.json")["calibration"]["detail_floor"]
    spec=importlib.util.spec_from_file_location("colour",MODEL_DIR/"color_features.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    reports={"rgb_reference":ref[1],"per_scene":{}}
    export=[]
    with encoder("사과_추적_지름_예상무게.mp4",1440,794) as stream:
        for split,names in (("validation",VAL),("reviewed_test",TEST)):
            total=[]
            for name in names:
                feat=mod.features if name in TEST else None
                frames,_,selected=process(name,floor,feat)
                meta=load(WORK/"segments"/f"{name}.json")
                refs=load(OUT/"cache"/f"coco_{name}.json")
                selected=corroborate(frames,selected,refs,meta["width"],meta["height"])
                selected=recover(frames,selected,refs,name,floor,feat)
                counts=count(matches(name,frames,"refined"),selected)
                reports["per_scene"][name]=metrics(counts)
                total.append(counts)
                if name in TEST:
                    rgb_scene(stream,name,frames,selected,ref,export)
                print(name,counts,flush=True)
            reports[split]=metrics(np.sum(total,axis=0))
        rgbd_examples(stream,export)
    with (OUT/"사과별_지름_예상무게.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(export[0]))
        writer.writeheader()
        writer.writerows(export)
    save("size_video_results.json",reports)
    print(reports["reviewed_test"],flush=True)


if __name__=="__main__":
    main()
