"""Re-evaluate stored visible apple masks at native resolution, then try fixed RGB refinement."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent  # haerin/2026-11-28: experiment folders and 통합데모_개선본
EARLIER = WEEK.parent / "2026-11-16"  # stored COCO detections and YOLO weights
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))  # RGB-D archive and images, not in Git
sys.path.insert(0, str(WEEK / "통합데모_개선본"))
from detection_input import encode_rle, load_detections, decode_rle

TOLERANCE = 2
IOU_MIN = 0.5


def binary_mask(instance, shape):
    if "segmentation" in instance:
        return decode_rle(instance["segmentation"], shape)
    mask = Image.new("1", (shape[1], shape[0]))
    ImageDraw.Draw(mask).polygon([tuple(pt) for pt in instance["polygon"]], fill=1)
    return np.asarray(mask)


def bounds(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def refine(rgb, mask):
    """Only RGB and the predicted mask are inputs. Preserve fixed foreground/background seeds."""
    left, top, right, bottom = bounds(mask)
    radius = int(np.clip(round(0.06 * np.sqrt(4 * mask.sum() / np.pi)), 4, 14))
    margin = radius + 5
    l, t = max(0, left - margin), max(0, top - margin)
    r, b = min(mask.shape[1], right + margin), min(mask.shape[0], bottom + margin)
    original = mask[t:b, l:r].astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    core = cv2.erode(original, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if core.sum() < 9:
        return mask.copy()
    shell = cv2.dilate(original, kernel) > 0
    trimap = np.full(original.shape, cv2.GC_BGD, dtype="uint8")
    trimap[shell] = cv2.GC_PR_BGD
    trimap[original.astype(bool)] = cv2.GC_PR_FGD
    trimap[core] = cv2.GC_FGD
    cv2.setRNGSeed(17)
    cv2.grabCut(np.ascontiguousarray(rgb[t:b, l:r, ::-1]), trimap, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    corrected = np.zeros(mask.shape, dtype=bool)
    corrected[t:b, l:r] = (trimap & 1).astype(bool)
    return corrected


def boundary(mask):
    eroded = cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8"),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & ~eroded.astype(bool)


def compare_pair(truth, pred):
    inter = (truth & pred).sum()
    union = truth | pred
    l, t, r, b = bounds(union)
    tr, pr = truth[t:b, l:r], pred[t:b, l:r]
    a, c = boundary(tr), boundary(pr)
    dist_a = cv2.distanceTransform((~a).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist_c = cv2.distanceTransform((~c).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    bp, br = float((dist_a[c] <= TOLERANCE).mean()), float((dist_c[a] <= TOLERANCE).mean())
    return dict(iou=float(inter / union.sum()), truth_px=int(tr.sum()), pred_px=int(pr.sum()),
                missing_px=int((tr & ~pr).sum()), excess_px=int((pr & ~tr).sum()),
                boundary_precision=bp, boundary_recall=br,
                boundary_f1=2 * bp * br / (bp + br) if bp + br else 0.0)


def score_image(name, gt, detections, gt_masks, pred_masks):
    candidates = []
    for i, a in enumerate(gt_masks):
        for j, b in enumerate(pred_masks):
            intersection = (a & b).sum()
            if intersection:
                candidates.append((intersection / (a.sum() + b.sum() - intersection), i, j))
    matched_gt, matched_pred, rows = set(), set(), []
    for iou, i, j in sorted(candidates, reverse=True):
        if iou < IOU_MIN:
            break
        if i in matched_gt or j in matched_pred:
            continue
        matched_gt.add(i)
        matched_pred.add(j)
        rows.append(dict(image=name, gt=str(gt[i]["id"]), pred=str(detections[j]["id"]),
                         status="matched", **compare_pair(gt_masks[i], pred_masks[j])))
    for i, a in enumerate(gt_masks):
        if i not in matched_gt:
            rows.append(dict(image=name, gt=str(gt[i]["id"]), pred="", status="missed",
                             truth_px=int(a.sum()), pred_px=0, missing_px=int(a.sum()), excess_px=0))
    for j, b in enumerate(pred_masks):
        if j not in matched_pred:
            rows.append(dict(image=name, gt="", pred=str(detections[j]["id"]), status="unmatched_prediction",
                             truth_px=0, pred_px=int(b.sum()), missing_px=0, excess_px=int(b.sum())))
    return rows


def summarize(rows):
    pairs = [r for r in rows if r["status"] == "matched"]
    trues = sum(r["status"] != "unmatched_prediction" for r in rows)
    def areas(group):
        sums = {k: sum(r[k] for r in group) for k in ("truth_px", "pred_px", "missing_px", "excess_px")}
        sums["missing_fraction_of_truth"] = sums["missing_px"] / sums["truth_px"] if sums["truth_px"] else None
        sums["excess_fraction_of_predictions"] = sums["excess_px"] / sums["pred_px"] if sums["pred_px"] else None
        return sums
    scores = {f"matched_mean_{k}": float(np.mean([x[k] for x in pairs])) if pairs else None
              for k in ("iou", "boundary_precision", "boundary_recall", "boundary_f1")}
    return dict(gt=trues, predictions=sum(r["status"] != "missed" for r in rows), matches=len(pairs),
                missed=trues-len(pairs), unmatched_predictions=sum(r["status"] == "unmatched_prediction" for r in rows),
                **scores, all_gt_mean_boundary_f1_missing_zero=sum(r["boundary_f1"] for r in pairs) / trues if trues else None,
                matched_areas=areas(pairs), all_instance_areas=areas(rows))


def show_case(fig_data, r1, r2, index):
    name, idx = r1["image"], r1["gt"]
    rgb, gs, ps, rs = fig_data[name]
    gt = gs[idx]
    pred = ps.get(r1["pred"], np.zeros_like(gt))
    refined = rs.get(r2["pred"], np.zeros_like(gt))
    x0, y0, x1, y1 = bounds(gt | pred | refined)
    # The same field of view and scale are used in all four columns of a row.
    extent = max(x1-x0, y1-y0) * 1.65
    cx, cy = (x0+x1)/2, (y0+y1)/2
    box = (max(0, int(cx-extent/2)),max(0, int(cy-extent/2)),min(rgb.shape[1], int(cx+extent/2)),min(rgb.shape[0], int(cy+extent/2)))
    source = Image.fromarray(rgb)
    tiles = []
    for mask, color in ((None, None), (gt, "#F5D84D"), (pred, "#4EDADF"), (refined, "#FF8599")):
        tile = source.copy()
        if mask is not None and mask.any():
            d = ImageDraw.Draw(tile)
            contours = cv2.findContours(mask.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
            for contour in contours:
                points = [tuple(map(int, p)) for p in contour.reshape(-1, 2)]
                d.line(points + points[:1], fill=color, width=2)
        tile = tile.crop(box)
        tile.thumbnail((306, 206),Image.Resampling.LANCZOS) if tile.width>306 or tile.height>206 else None
        sized = tile.resize((round(tile.width * min(306/tile.width,206/tile.height)),round(tile.height*min(306/tile.width,206/tile.height))),Image.Resampling.LANCZOS)
        tiles.append(sized)
    return name, idx, tiles


def make_figure(base, revised, fig_data, out):
    labels = {(r["image"],r["gt"]):r for r in revised if r["gt"]}
    common = [(r, labels[(r["image"],r["gt"])]) for r in base if r["status"]=="matched" and labels[(r["image"],r["gt"])]["status"]=="matched"]
    delta = lambda p: p[1]["boundary_f1"]-p[0]["boundary_f1"]
    selected = [("가장 큰 경계 F1 상승",max(common,key=delta)),("가장 큰 경계 F1 하락",min(common,key=delta))]
    m = max((r for r in base if r["status"]=="missed"),key=lambda r:r["truth_px"])
    selected.append(("주석 면적이 가장 큰 누락", (m,labels[(m["image"],m["gt"])])))
    canvas = Image.new("RGB", (1432,1012), "#F8F7F0")
    d=ImageDraw.Draw(canvas)
    font = lambda size, bold=False: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf",size)
    d.text((25,12),"사과의 보이는 경계와 모델 윤곽",font=font(34,True),fill="#153C31")
    d.text((27,64),"같은 확대 영역에서 색 선을 대조합니다. 잎 뒤에 가려진 외곽은 주석에서 제외합니다.",font=font(19),fill="#40594C")
    for i,heading in enumerate(["원본 사진","사람 주석 · 노랑","기존 예측 · 청록","RGB 보정 · 분홍"]):
        d.text((28+350*i,105),heading,font=font(23,True),fill="#153C31")
    for i,(label,(a,b)) in enumerate(selected):
        y=149+i*275
        name,idx,tiles=show_case(fig_data,a,b,i)
        for j,tile in enumerate(tiles):
            x=28+j*350
            d.rectangle((x,y,x+315,y+209),fill="#E2E8DE")
            canvas.paste(tile,(x+(316-tile.width)//2,y+(210-tile.height)//2))
        msg=f"{label}   {name.removesuffix('.png')} · 사과 {idx}"
        if a["status"]==b["status"]=="matched":
            msg+=f"     경계 F1  {a['boundary_f1']:.2f} → {b['boundary_f1']:.2f}     마스크 IoU  {a['iou']:.2f} → {b['iou']:.2f}"
        else:
            msg+="     기존·보정 모두 매칭된 예측 없음" if b["status"]=="missed" else "     보정 후 매칭됨"
        d.text((28,y+216),msg,font=font(20,True),fill="#153C31")
    d.text((28,977),"YOLOv8x-seg (COCO) 저장 결과 · 5개 정지 장면 · 경계 허용 거리 2 px · 사진·주석  Gené-Mola 외, AmodalAppleSize_RGB-D (CC BY 4.0)",font=font(16),fill="#46564B")
    canvas.save(out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detections", type=Path, default=EARLIER/"통합데모/detections_coco_x-seg")
    ap.add_argument("--gt", type=Path, default=WEEK/"통합/주석윤곽")
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=HERE)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    predictions_dir=args.out/"보정마스크"
    predictions_dir.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    original, refined, fig_data=[],[],{}
    for sample in sorted(args.gt.glob("*_검출입력예시.json")):
        g=json.loads(sample.read_text(encoding="utf-8"));name=g["image"];gt=g["instances"]
        image=next((args.data_root/"ripeness").glob("*/images/"+name))
        with Image.open(image) as img:
            rgb=np.array(img.convert("RGB"))
        shape=rgb.shape[:2]; det=load_detections(args.detections,name,shape[::-1])
        G=[binary_mask(v,shape) for v in gt]; P=[binary_mask(v,shape) for v in det]
        R=[refine(rgb,m) for m in P]
        original+=score_image(name,gt,det,G,P);refined+=score_image(name,gt,det,G,R)
        fig_data[name]=(rgb,{str(v["id"]):m for v,m in zip(gt,G)},{str(v["id"]):m for v,m in zip(det,P)},{str(v["id"]):m for v,m in zip(det,R)})
        masks=[dict(id=v["id"],score=v["score"],segmentation=encode_rle(m)) for v,m in zip(det,R)]
        (predictions_dir/(Path(name).stem+".json")).write_text(json.dumps(dict(image=name,instances=masks)),encoding="utf-8")
    before,after=summarize(original),summarize(refined)
    metadata=json.loads((args.detections/"yolo_timing.json").read_text(encoding="utf-8")) if (args.detections/"yolo_timing.json").exists() else {}
    data=dict(images=list(fig_data),detection_provenance={k:metadata.get(k) for k in ["weights","imgsz","classes","conf"]},
              boundary_tolerance_px=TOLERANCE,matching_minimum_iou=IOU_MIN,before=before,after=after)
    (args.out/"외곽선_검증결과.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    rows=[dict(stage=k,**r) for k,vals in (("original",original),("refined",refined)) for r in vals]
    with (args.out/"사과별_윤곽오차.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    make_figure(original,refined,fig_data,args.out/"외곽선_원본_주석_예측_보정.png")
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
