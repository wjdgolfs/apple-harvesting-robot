"""Where do background outlines come from? (analysis venv)
Test scenes: each displayed detection is matched to the ground truth (same rule as matches/count: IoU >= 0.5, small
and ignore-blob detections exempt); the unmatched ones are false outlines. Their confidence, source model, track
length, size and SAM-outline shape are compared with the matched ones. Team-mate clip: one tile per tracked apple
(the frame where it is largest) for a visual check. Output: fp_audit.json, fp_tiles_<scene>.jpg
"""
import json
import pickle
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from orchard_demo import OUT, TEST, WORK, matches
from refine_foreground import image_at

FONT = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 15)


def shape_of(contours):
    c = max((np.asarray(c, np.int32).reshape(-1, 1, 2) for c in contours), key=cv2.contourArea)
    a = cv2.contourArea(c); hull = cv2.contourArea(cv2.convexHull(c)); per = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    return dict(solidity=a / max(hull, 1), circularity=4 * np.pi * a / max(per * per, 1), aspect=max(w, h) / max(min(w, h), 1), width=w)


def load_all():
    keep = pickle.loads((OUT / "cache" / "selected_frames.pkl").read_bytes())
    keep.update(pickle.loads((OUT / "cache" / "selected_frames_friend_t1.pkl").read_bytes()))
    sam = {}
    for n in TEST + ("friend_t1",):
        sam.update(json.loads((OUT / "cache" / f"sam_outlines_{n}.json").read_text(encoding="utf-8")))
    return keep, sam


def audit_test(keep, sam):
    rows = []
    for name in TEST:
        frames, selected = keep[name]
        table = matches(name, frames, "refined")
        life = defaultdict(int)
        for k, ids in selected.items():
            for i in ids:
                life[frames[k][i]["track"]] += 1
        for k, (iou, exempt) in table.items():
            ids = selected.get(k, [])
            hit = set()
            if iou.size and ids:
                sub = iou[:, ids]
                gi, pj = linear_sum_assignment(-sub)
                hit = {ids[j] for g, j in zip(gi, pj) if sub[g, j] >= .5}
            for i in ids:
                if exempt[i] and i not in hit:
                    continue
                p = frames[k][i]
                key = f"{name}/{k}/{int(p['track'])}"
                sh = shape_of(sam[key]) if key in sam else shape_of(p["refined"])
                rows.append(dict(scene=name, frame=k, track=int(p["track"]), fp=i not in hit, conf=float(p["conf"]),
                                 model=p.get("model", "v4s"), life=life[p["track"]], **sh))
    return rows


def summarize(rows):
    out = {}
    for fp in (False, True):
        r = [x for x in rows if x["fp"] == fp]
        out["false" if fp else "correct"] = dict(n=len(r), **{k: dict(median=round(float(np.median([x[k] for x in r])), 3),
                                                                    p10=round(float(np.percentile([x[k] for x in r], 10)), 3))
                                                              for k in ("conf", "life", "solidity", "circularity", "aspect", "width")},
                                                 nano_share=round(float(np.mean([x["model"] == "v4n" for x in r])), 3) if r else None)
    return out


def tiles(keep, sam, name):
    frames, selected = keep[name]
    best = {}
    for k, ids in selected.items():
        for i in ids:
            p = frames[k][i]
            a = (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
            if a > best.get(p["track"], (0,))[0]:
                best[p["track"]] = (a, k, i)
    T, cols = 150, 10
    tracks = sorted(best)
    sheet = Image.new("RGB", (cols * (T + 4), ((len(tracks) + cols - 1) // cols) * (T + 4)), "white")
    life = defaultdict(int)
    for k, ids in selected.items():
        for i in ids:
            life[frames[k][i]["track"]] += 1
    for n, t in enumerate(tracks):
        _, k, i = best[t]
        p = frames[k][i]
        img = cv2.cvtColor(image_at(name, k), cv2.COLOR_BGR2RGB)
        key = f"{name}/{k}/{int(t)}"
        cs = sam.get(key) or [np.asarray(c).reshape(-1, 2).tolist() for c in p["refined"]]
        cv2.polylines(img, [np.asarray(c, np.int32).reshape(-1, 1, 2) for c in cs], True, (255, 0, 255), 2)
        x1, y1, x2, y2 = p["box"]; m = max(x2 - x1, y2 - y1) * .6 + 10
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crop = Image.fromarray(img).crop((int(max(0, cx - m)), int(max(0, cy - m)), int(min(img.shape[1], cx + m)), int(min(img.shape[0], cy + m))))
        crop.thumbnail((T, T))
        tile = Image.new("RGB", (T, T), (30, 30, 30)); tile.paste(crop, (0, 0))
        d = ImageDraw.Draw(tile); d.rectangle([0, 0, 92, 18], fill=(0, 0, 0))
        d.text((2, 0), f"{t} {p['conf']:.2f} {life[t]}f", font=FONT, fill=(255, 255, 0))
        sheet.paste(tile, ((n % cols) * (T + 4), (n // cols) * (T + 4)))
    sheet.save(OUT / f"fp_tiles_{name}.jpg", quality=88)
    return len(tracks)


def main():
    keep, sam = load_all()
    rows = audit_test(keep, sam)
    s = summarize(rows)
    by_scene = {n: sum(r["fp"] for r in rows if r["scene"] == n) for n in TEST}
    fp_tracks = sorted({(r["scene"], r["track"], r["life"], r["model"]) for r in rows if r["fp"]})
    (OUT / "fp_audit.json").write_text(json.dumps(dict(summary=s, fp_by_scene=by_scene, fp_tracks=fp_tracks), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))
    print(by_scene)
    print("fp tracks (scene, track, frames shown, model):", fp_tracks)
    print("friend tiles", tiles(keep, sam, "friend_t1"))


if __name__ == "__main__":
    main()
