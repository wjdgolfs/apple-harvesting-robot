"""Refine visible fruit boundaries and screen severely defocused candidates.

Use the existing analysis Python. Threshold fitting reads only the training segments.
All temporal decisions use the current and previous observations.
"""
import importlib.util
from collections import defaultdict, deque

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from orchard_demo import (OUT, WORK, TEST, VAL, SCENES, bitmap, choose, count,
                          font, load, matches, metrics, polys, prepare, records, rows, save)
from render_demo import BG, WHITE, MINT, MODEL_DIR, color_labels, draw, encoder


def image_at(name, k):
    file = WORK / "frames" / name / f"{k:04d}.png"
    return cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)


def local_mask(contours, img_shape, pad):
    x, y, w, h = cv2.boundingRect(np.concatenate(contours))
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(img_shape[1], x+w+pad), min(img_shape[0], y+h+pad)
    offset = np.array([x0, y0], np.int32)
    mask = bitmap([c-offset for c in contours], y1-y0, x1-x0)
    return offset, mask


def detail_map(image):
    # Fine luminance variation inside the object. Excluding the rim prevents a
    # sharp foreground leaf against blurry background from dominating the score.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.abs(gray - cv2.GaussianBlur(gray, (0,0), 1.6))


def detail_score(contours, detail):
    (x,y), mask = local_mask(contours, detail.shape, 2)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    inside = dist > min(12, max(1, dist.max() * .24))
    samples = detail[y:y+mask.shape[0], x:x+mask.shape[1]][inside]
    return float(np.percentile(samples, 85)) if samples.size else 0.


def fit():
    values = []
    for path in sorted((WORK / "segments").glob("*.json")):
        if load(path)["role"] != "train":
            continue
        for row in rows(WORK / "labels" / f"{path.stem}.jsonl")[::10]:
            detail = detail_map(image_at(path.stem, row["frame"]))
            for apple in row["apples"]:
                c = polys(apple)
                if c and apple["box"][2]-apple["box"][0] >= 24:
                    values.append(detail_score(c, detail))
    threshold = float(np.percentile(values, 3))
    return {"train_apple_observations":len(values), "percentile":3, "detail_floor":threshold}


def refine(bgr, contours):
    _, _, w, h = cv2.boundingRect(np.concatenate(contours))
    radius = int(np.clip(round(min(w,h)*.055), 2, 14))
    origin, mask = local_mask(contours, bgr.shape, radius+3)
    x, y = origin
    crop = bgr[y:y+mask.shape[0], x:x+mask.shape[1]]
    original_h, original_w = mask.shape
    scale = min(1., 320/max(mask.shape))
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (crop.shape[1],crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    r = max(1, round(radius*scale))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,2*r+1))
    fg, support = cv2.erode(mask, k), cv2.dilate(mask, k)
    if fg.sum()<10 or (support==0).sum()<10:
        return contours
    seed = np.full_like(mask, cv2.GC_BGD)
    seed[support>0], seed[mask>0], seed[fg>0] = cv2.GC_PR_BGD, cv2.GC_PR_FGD, cv2.GC_FGD
    cv2.setRNGSeed(17)
    cv2.grabCut(crop, seed, None, np.zeros((1,65)), np.zeros((1,65)), 2, cv2.GC_INIT_WITH_MASK)
    cut = seed % 2
    if scale < 1:
        cut = cv2.resize(cut, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    parts,_ = cv2.findContours(cut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1,2)+origin for c in parts if cv2.contourArea(c)>=4] or contours


def boundary_f1(a,b):
    x,y,w,h = cv2.boundingRect(np.concatenate(a+b))
    shift = np.array([x-5,y-5])
    kernel = np.ones((3,3),np.uint8)
    edges = []
    for cs in (a,b):
        m = bitmap([c-shift for c in cs],h+10,w+10)
        edges.append(m-cv2.erode(m,kernel))
    e,f = edges
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    p = (e & cv2.dilate(f,window)).sum()/max(int(e.sum()),1)
    r = (f & cv2.dilate(e,window)).sum()/max(int(f.sum()),1)
    return float(2*p*r/max(p+r,1e-9))


def evaluate_scene(name, frames, before, after):
    initial, final = matches(name,frames,"smooth"), matches(name,frames,"refined")
    before_counts = count(initial,before)
    after_counts = count(final,after)
    paired = []
    for row in rows(WORK / "labels" / f"{name}.jsonl"):
        k = row["frame"]
        if k not in initial:
            continue
        ids = before.get(k,[])
        matrix = initial[k][0][:,ids]
        gi, pj = linear_sum_assignment(-matrix)
        gt = [polys(a) for a in row["apples"] if a["box"][2]-a["box"][0]>=24]
        for g,j in zip(gi,pj):
            i = ids[j]
            if matrix[g,j]>=.5 and i in after.get(k,[]):
                p = frames[k][i]
                paired.append([boundary_f1(p["smooth"],gt[g]),boundary_f1(p["refined"],gt[g]),
                               matrix[g,j], final[k][0][g,i]])
    return before_counts,after_counts,paired


def corroborate(frames, selected, reference, width, height):
    """Require independent support only when the camera clearly shows a close apple."""
    last_seen = {}
    result = {}
    for k,indices in selected.items():
        boxes = np.asarray(reference[k],float).reshape(-1,4)
        close = False
        for i in indices:
            p = frames[k][i]
            b = np.asarray(p["box"])
            extent = np.maximum(0, np.minimum(b[2:],boxes[:,2:])-np.maximum(b[:2],boxes[:,:2]))
            inter = np.prod(extent,axis=1)
            union = np.prod(b[2:]-b[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-inter
            if np.any(inter/np.maximum(union,1)>=.5):
                last_seen[p["track"]] = k
                close |= (b[2]-b[0]>=.25*width or b[3]-b[1]>=.25*height)
        result[k] = [i for i in indices if not close or k-last_seen.get(frames[k][i]["track"],-10)<=2]
    return result


def process(name, threshold, feature_fn):
    frames = prepare(records(name,"v4s"))
    selected = choose(frames,load(OUT / "validation.json")["display_preset"]["params"])
    kept = {}
    history = defaultdict(lambda: deque(maxlen=3))
    for k,ps in sorted(frames.items()):
        bgr = image_at(name,k)
        detail = detail_map(bgr)
        kept[k] = []
        for p in ps:
            p["refined"] = p["smooth"]
        for i in selected.get(k,[]):
            p = ps[i]
            obs = history[p["track"]]
            obs.append((k,detail_score(p["smooth"],detail)))
            if np.median([v for t,v in obs if k-t<=2]) < threshold:
                continue
            p["refined"] = refine(bgr,p["smooth"])
            kept[k].append(i)
            if feature_fn:
                (x,y),mask = local_mask(p["refined"],bgr.shape,0)
                pixels = bgr[y:y+mask.shape[0], x:x+mask.shape[1]][mask>0, ::-1]
                p["features"] = feature_fn(pixels)
    return frames,selected,kept


def render(stream, name, frames, kept, before, thumb):
    meta = load(WORK / "segments" / f"{name}.json")
    decisions = color_labels(frames,kept)
    n,fps = meta["frames"],meta["fps"]
    repeats = np.bincount(np.minimum(n-1,np.floor(np.arange(round(n*30/fps))*fps/30+1e-7).astype(int)),minlength=n)
    title, note = font(26),font(17)
    for k in range(n):
        rgb = cv2.cvtColor(image_at(name,k), cv2.COLOR_BGR2RGB)
        indices = kept.get(k,[])
        result = draw(rgb,frames[k],indices,"refined",{i:decisions[k,i] for i in indices})
        pic = Image.new("RGB",(1280,812),BG)
        pic.paste(result,(0,50))
        d = ImageDraw.Draw(pic)
        d.text((18,6),SCENES[TEST.index(name)],font=title,fill=WHITE)
        d.text((820,15),f"근접 사과 교차 확인 · 경계 보정    |    표시 {len(indices)}개",font=note,fill=MINT)
        d.text((18,778),f"Pixabay {name.split('_')[0]}   ·   {meta['start_s']+k/fps:.1f}초     |     익음도는 보정한 윤곽 안의 색상 추정",font=note,fill=WHITE)
        if k == n//2 and name in (TEST[0],TEST[2]):
            previous = draw(rgb,frames[k],before.get(k,[]),"smooth")
            current = draw(rgb,frames[k],indices,"refined")
            offset = 45 + (0 if name == TEST[0] else 1)*270
            for j,im in enumerate((previous,current)):
                thumb.paste(im.resize((480,270),Image.Resampling.LANCZOS),(j*480,offset))
        for _ in range(repeats[k]):
            stream.write(pic.tobytes())


def main():
    calibration = fit()
    spec = importlib.util.spec_from_file_location("apple_colour",MODEL_DIR / "color_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = {"calibration":calibration,"segments":{}}
    thumb = Image.new("RGB",(960,585),BG)
    d = ImageDraw.Draw(thumb)
    for x,title in ((14,"이전 시연"),(494,"근접 사과 교차 확인 · 경계 보정")):
        d.text((x,8),title,font=font(21),fill=WHITE)
    with encoder("과수원_사과_배경분리.mp4",1280,812) as stream:
        for split,names in (("validation",VAL),("reviewed_test",TEST)):
            a,b,pairs = [],[],[]
            for name in names:
                frames,before,after = process(name,calibration["detail_floor"], mod.features if name in TEST else None)
                meta = load(WORK / "segments" / f"{name}.json")
                after = corroborate(frames,after,load(OUT/"cache"/f"coco_{name}.json"),meta["width"],meta["height"])
                pre,post,p = evaluate_scene(name,frames,before,after)
                a.append(pre)
                b.append(post)
                pairs.extend(p)
                report["segments"][name] = {"before":metrics(pre),"after":metrics(post)}
                if name in TEST:
                    render(stream,name,frames,after,before,thumb)
                print(name,pre,post,flush=True)
            report[split] = {"before":metrics(np.sum(a,axis=0)),"after":metrics(np.sum(b,axis=0)),
                             "paired_count":len(pairs),"paired_boundary_f1_before_after_and_iou_before_after":np.mean(pairs,axis=0).tolist() if pairs else None}
    thumb.save(OUT/"근접_배경분리_전후.jpg",quality=92)
    save("foreground_confirmed_results.json",report)
    print(report["reviewed_test"],flush=True)


if __name__=="__main__":
    main()
