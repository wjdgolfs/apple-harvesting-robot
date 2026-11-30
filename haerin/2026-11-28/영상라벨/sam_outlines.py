"""Stage 2 (YOLO venv): trace each selected apple again with SAM 2.1 on an enlarged crop, then a light correction.

For every apple that detect_more.py --export-selected kept (test scenes) and every apple of the two RGB-D photos,
the area around its box (+30%, at least 16 px) is cropped; SAM 2.1 base sees it at 1024 px with the box and one point
deep inside the current outline (where the distance to its edge is largest), so it segments the fruit and leaves the
leaves in front out. Correction: holes inside the fruit (stalk cavity, highlights) are filled, the edge is closed
lightly (radius 3% of the fruit, at most 6 px) and rounded; nothing is filled across a leaf. If SAM's mask overlaps
the current outline by less than IoU 0.5 it probably took a leaf or a neighbour, and the current outline is kept.
Output: cache/sam_outlines.json {"<scene>/<frame>/<track>" or "<photo>/<id>": [contour, ...]} and a check sheet.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "검출재학습"
TEAM = Path("C:/apple-harvest-vision/haerin/2026-11-28")
DATA = Path("D:/Apple-harvest-data")
TEST = ("91515_t1", "126036_t1", "47166_t1", "90990_t1")
PHOTOS = ("_MG_2669_18", "_MG_2756_08")


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def raster(contours, shape):
    m = np.zeros(shape, np.uint8)
    for c in contours:
        cv2.fillPoly(m, [np.asarray(c, np.int32).reshape(-1, 1, 2)], 1)
    return m


def decode_rle(seg, shape):
    counts = seg["counts"]
    return np.repeat(np.arange(len(counts)) % 2 == 1, counts).reshape(shape, order="F").astype(np.uint8)


def chaikin(pts, rounds=2):
    p = pts.astype(np.float32)
    for _ in range(rounds):
        q = np.roll(p, -1, axis=0)
        p = np.stack([.75 * p + .25 * q, .25 * p + .75 * q], axis=1).reshape(-1, 2)
    return p


def polish(m):
    """Fill holes, close lightly, keep the largest piece, round the edge. Returns float contour or None."""
    m = (m > 0).astype(np.uint8)
    if m.sum() < 20:
        return None
    flood = np.pad(1 - m, 1, constant_values=1)
    cv2.floodFill(flood, None, (0, 0), 2)
    m = (m | (flood[1:-1, 1:-1] == 1)).astype(np.uint8)  # pixels not reachable from outside = holes
    x, y, w, h = cv2.boundingRect(m)
    r = int(np.clip(round(min(w, h) * .03), 1, 6))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    parts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not parts:
        return None
    c = cv2.approxPolyDP(max(parts, key=cv2.contourArea), .8, True).reshape(-1, 2)
    return chaikin(c) if len(c) >= 3 else None


def trace(model, img, box, prior):
    """SAM on an enlarged crop around box; prior = current outline mask (full image). Returns contour or None."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    mg = max(16, .3 * max(x2 - x1, y2 - y1))
    cx1, cy1 = int(max(0, x1 - mg)), int(max(0, y1 - mg))
    cx2, cy2 = int(min(W, x2 + mg)), int(min(H, y2 + mg))
    crop = img[cy1:cy2, cx1:cx2]
    pc = prior[cy1:cy2, cx1:cx2]
    if pc.sum() < 20:
        return None
    dist = cv2.distanceTransform(pc, cv2.DIST_L2, 5)
    py, px = np.unravel_index(dist.argmax(), dist.shape)
    r = model.predict(crop, bboxes=[[x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]], points=[[[px, py]]], labels=[[1]],
                      device=0, verbose=False)[0]
    if r.masks is None:
        return None
    m = r.masks.data[0].cpu().numpy().astype(np.uint8)
    if m.shape != pc.shape:
        m = cv2.resize(m, (pc.shape[1], pc.shape[0]), interpolation=cv2.INTER_NEAREST)
    inter, union = (m & pc).sum(), (m | pc).sum()
    if union == 0 or inter / union < .5:
        return None
    c = polish(m)
    return None if c is None else c + [cx1, cy1]


def main(scenes=TEST, photos=PHOTOS, out_name="sam_outlines.json"):
    model = SAM(str(TEAM / "weights/sam2.1_b.pt"))
    out, kept, fallback = {}, 0, 0
    for name in scenes:
        sel = json.loads((HERE / "cache" / f"selected_{name}.json").read_text(encoding="utf-8"))
        for k, items in sorted(sel.items(), key=lambda kv: int(kv[0])):
            img = imread(WORK / "frames" / name / f"{int(k):04d}.png")
            for it in items:
                c = trace(model, img, it["box"], raster(it["refined"], img.shape[:2]))
                if c is None:
                    fallback += 1
                    continue
                out[f"{name}/{k}/{it['track']}"] = [np.rint(c).astype(int).tolist()]
                kept += 1
        print(name, "done", kept, "traced,", fallback, "kept the previous outline", flush=True)
    for stem in photos:
        raw = json.loads((TEAM / "검출재학습/지름/검출마스크_5장_v4s/raw" / f"{stem}.json").read_text(encoding="utf-8"))
        path = next(p for s in ("test", "val", "train") if (p := DATA / "ripeness" / s / "images" / f"{stem}.png").exists())
        img = imread(path)
        for inst in raw["instances"]:
            m = decode_rle(inst["segmentation"], img.shape[:2])
            ys, xs = np.nonzero(m)
            c = trace(model, img, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], m)
            if c is None:
                fallback += 1
                continue
            out[f"{stem}/{inst['id']}"] = [np.rint(c).astype(int).tolist()]
            kept += 1
        print(stem, "done", flush=True)
    (HERE / "cache" / out_name).write_text(json.dumps(out), encoding="utf-8")
    print("traced", kept, "fallback", fallback)


def trace_frame(model, img, items):
    """Batched variant for crowded clips: one SAM 2 pass per frame with every apple's box and inner point
    (the image encoder runs once instead of once per apple). Same checks and correction as trace()."""
    H, W = img.shape[:2]
    priors = [raster(it["refined"], (H, W)) for it in items]
    boxes, points, keep = [], [], []
    for j, (it, pr) in enumerate(zip(items, priors)):
        if pr.sum() < 20:
            continue
        dist = cv2.distanceTransform(pr, cv2.DIST_L2, 5)
        py, px = np.unravel_index(dist.argmax(), dist.shape)
        boxes.append(it["box"]); points.append([[px, py]]); keep.append(j)
    out = {}
    if not keep:
        return out
    r = model.predict(img, bboxes=boxes, points=points, labels=[[1]] * len(points), device=0, verbose=False)[0]
    if r.masks is None:
        return out
    masks = r.masks.data.cpu().numpy().astype(np.uint8)
    for j, m in zip(keep, masks):
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        pr = priors[j]
        inter, union = (m & pr).sum(), (m | pr).sum()
        if union == 0 or inter / union < .5:
            continue
        c = polish(m)
        if c is not None:
            out[j] = c
    return out


def main_batched(name):
    model = SAM(str(TEAM / "weights/sam2.1_b.pt"))
    sel = json.loads((HERE / "cache" / f"selected_{name}.json").read_text(encoding="utf-8"))
    out, total = {}, 0
    for k, items in sorted(sel.items(), key=lambda kv: int(kv[0])):
        img = imread(WORK / "frames" / name / f"{int(k):04d}.png")
        traced = trace_frame(model, img, items)
        total += len(items)
        for j, c in traced.items():
            out[f"{name}/{k}/{items[j]['track']}"] = [np.rint(c).astype(int).tolist()]
    (HERE / "cache" / f"sam_outlines_{name}.json").write_text(json.dumps(out), encoding="utf-8")
    print(name, "traced", len(out), "of", total, flush=True)


if __name__ == "__main__":
    import sys
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    if names and "--batch" in sys.argv:
        for n in names:
            main_batched(n)
    elif names:  # e.g. friend_t1: only these scenes, no photos, own output file
        main(tuple(names), (), f"sam_outlines_{'_'.join(names)}.json")
    else:
        main()
