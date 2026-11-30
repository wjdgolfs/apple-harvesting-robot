"""Evaluate a causal display filter on cached v4s tracks and render the same contours.

Run with the project's analysis Python. Validation predictions use the original
영상확인/track_ripeness.py on 28122_c_hq.mp4 and 128720_b_hq.mp4 with close_v4s.pt.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
WORK = OUT.parent / "검출재학습"
TEAM = Path("C:/apple-harvest-vision/haerin/2026-11-28")
VAL = ("28122_c", "128720_b")
TEST = ("91515_t1", "126036_t1", "47166_t1", "90990_t1")
SCENES = ("흐린 배경 속 붉은 사과", "카메라가 이동하는 작은 사과 군집", "화면을 채운 근접 사과", "가지에 모여 있는 초록 사과")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def records(name, model):
    path = OUT / "cache" if name in VAL else WORK / "preds" / model
    frames = defaultdict(list)
    for row in rows(path / f"{name}.jsonl"):
        frames[row["frame"]].append(row)
    return frames


def polys(row):
    return [np.asarray(c, np.int32) for c in row["contours"] if len(c) >= 3]


def bitmap(contours, h, w):
    mask = np.zeros((h, w), np.uint8)
    for c in contours:
        cv2.fillPoly(mask, [c], 1)
    return mask


def stabilize(current, previous):
    # Register the last observed outline to the current centre. Restrict blending
    # to consecutive observations with similar silhouettes (no invented frames).
    x, y, w, h = cv2.boundingRect(np.concatenate(current))
    px, py, pw, ph = cv2.boundingRect(np.concatenate(previous))
    offset = np.rint([x - px + (w - pw) / 2, y - py + (h - ph) / 2]).astype(np.int32)
    shifted = [c + offset for c in previous]
    ox, oy, ow, oh = cv2.boundingRect(np.concatenate(current + shifted))
    origin = np.array([ox - 2, oy - 2], np.int32)
    a, b = [bitmap([c - origin for c in shapes], oh + 4, ow + 4) for shapes in (current, shifted)]
    if (a & b).sum() < 0.70 * (a | b).sum():
        return current
    def signed(m):
        return cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    blended = (0.72 * signed(a) + 0.28 * signed(b) > 0).astype(np.uint8)
    cc, _ = cv2.findContours(blended, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2) + origin for c in cc if len(c) >= 3] or current


def prepare(frames):
    previous = {}
    for k in sorted(frames):
        for p in frames[k]:
            c = polys(p)
            p["raw"] = c
            p["smooth"] = c
            if not c:
                p["solidity"] = 0
                continue
            hull = cv2.contourArea(cv2.convexHull(np.concatenate(c)))
            p["solidity"] = sum(cv2.contourArea(part) for part in c) / max(hull, 1)
            last = previous.get(p["track"])
            if last and last[0] == k - 1:
                p["smooth"] = stabilize(c, last[1])
            previous[p["track"]] = k, c
    return frames


def choose(frames, params):
    threshold, confirmations, shape_gate = params
    recent = defaultdict(list)
    selected = {}
    for k in sorted(frames):
        keep = []
        for i, p in enumerate(frames[k]):
            if not p["raw"] or p["conf"] < threshold:
                continue
            if shape_gate and p["conf"] < 0.60 and (p["area"] < 100 or p["solidity"] < 0.55):
                continue
            key = p["track"]
            recent[key] = [f for f in recent[key] if k - 4 <= f < k] + [k]
            if len(recent[key]) >= confirmations:
                keep.append(i)
        selected[k] = keep
    return selected


def inspect_shape(contours, h, w):
    if not contours:
        return (0, 0, 0, 0), np.zeros((0, 0), np.uint8), 0
    x, y, bw, bh = cv2.boundingRect(np.concatenate(contours))
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + bw), min(h, y + bh)
    m = bitmap([c - [x1, y1] for c in contours], y2 - y1, x2 - x1)
    return (x1, y1, x2, y2), m, cv2.countNonZero(m)


def intersection(a, b):
    (x, y, r, d), ma, _ = a
    (u, v, s, t), mb, _ = b
    l, top, end, bot = max(x, u), max(y, v), min(r, s), min(d, t)
    if l >= end or top >= bot:
        return 0
    return cv2.countNonZero(ma[top-y:bot-y, l-x:end-x] & mb[top-v:bot-v, l-u:end-u])


def matches(name, frames, variant):
    meta = load(WORK / "segments" / f"{name}.json")
    h, w = meta["height"], meta["width"]
    table = {}
    for row in rows(WORK / "labels" / f"{name}.jsonl"):
        k = row["frame"]
        if name == "126036_t1" and k >= 30:
            break
        valid, tiny = [], []
        for item in row["apples"]:
            (valid if item["box"][2] - item["box"][0] >= 24 else tiny).append(inspect_shape(polys(item), h, w))
        ignore = inspect_shape([c for obj in row["ignore"] for c in polys(obj)], h, w)
        ps = frames.get(k, [])
        iou = np.zeros((len(valid), len(ps)))
        exempt = []
        for j, p in enumerate(ps):
            m = inspect_shape(p[variant], h, w)
            exempt.append(m[2] == 0 or p["box"][2] - p["box"][0] < 24 or
                          any(2 * intersection(m, blob) >= m[2] for blob in [ignore] + tiny))
            for i, g in enumerate(valid):
                shared = intersection(g, m)
                iou[i, j] = shared / max(g[2] + m[2] - shared, 1)
        table[k] = iou, exempt
    return table


def count(table, chosen, audit=None):
    tp = fp = fn = 0
    for k, (matrix, exempt) in table.items():
        indices = chosen.get(k, [])
        iou = matrix[:, indices]
        gi, pj = linear_sum_assignment(-iou)
        hit = {indices[j] for i, j in zip(gi, pj) if iou[i, j] >= 0.5}
        errors = [j for j in indices if j not in hit and not exempt[j]]
        if audit is not None:
            audit.extend((k, j) for j in errors)
        tp += len(hit)
        fp += len(errors)
        fn += matrix.shape[0] - len(hit)
    return [tp, fp, fn, len(table)]


def metrics(totals):
    tp, fp, fn, n = map(int, totals)
    return dict(tp=tp, fp=fp, fn=fn, frames=n, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1), fp_per_frame=fp/max(1, n))


def calibrate():
    data = [prepare(records(n, "v4s")) for n in VAL]
    tables = [matches(n, f, "smooth") for n, f in zip(VAL, data)]
    base = metrics(np.sum([count(matches(n, f, "raw"), choose(f, (.25, 1, False))) for n, f in zip(VAL, data)], axis=0))
    sweep = []
    for conf in (.25, .35, .45, .50, .60):
        for needed in (1, 2, 3):
            for gate in (False, True):
                params = conf, needed, gate
                score = metrics(np.sum([count(t, choose(f, params)) for t, f in zip(tables, data)], axis=0))
                sweep.append(dict(params=params, **score))
    # On validation retain recall within 3 percentage points. Rank by F1,
    # precision, then simplicity. Never tune on the four test segments.
    candidates = [s for s in sweep if s["recall"] >= base["recall"]-.03]
    if not candidates:
        raise ValueError("No candidate meets the validation recall floor")
    best = max(candidates, key=lambda s: (s["f1"], s["precision"], not s["params"][2], -s["params"][1], -s["params"][0]))
    demo = next(s for s in sweep if s["params"] == (.45, 3, True))
    save("validation.json", dict(segments=VAL, raw=base, selected=best, display_preset=demo, candidates=sweep))
    print("validation", best, flush=True)


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", size)


def audit_sheet(examples):
    canvas = Image.new("RGB", (900, 128 * ((len(examples)+3)//4)), "#18221e")
    d = ImageDraw.Draw(canvas)
    for index, (name, k, p) in enumerate(examples):
        path = WORK / "frames" / name / f"{k:04d}.png"
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        x, y, w, h = cv2.boundingRect(np.concatenate(p["raw"]))
        margin = max(25, int(max(w, h)*.22))
        cv2.polylines(img, p["raw"], True, (0, 215, 255), 2, cv2.LINE_AA)
        crop = img[max(0,y-margin):y+h+margin, max(0,x-margin):x+w+margin]
        tile = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        tile.thumbnail((218, 99))
        tx, ty = index % 4 * 225, index // 4 * 128
        canvas.paste(tile, (tx+(225-tile.width)//2, ty))
        d.text((tx+4, ty+100), f"{name.split('_')[0]}  f{k}  ID{p['track']}  {p['conf']:.2f}", font=font(13), fill="white")
    canvas.save(OUT / "불일치_검토.jpg", quality=91)


def evaluate():
    params = load(OUT / "validation.json")["display_preset"]["params"]
    totals = defaultdict(list)
    parts, examples = {}, []
    for name in TEST:
        frames = prepare(records(name, "v4s"))
        audit = []
        parts[name] = {}
        for label, variant, cfg in [("raw", "raw", (.25,1,False)), ("filtered", "smooth", params)]:
            result = count(matches(name, frames, variant), choose(frames, cfg), audit if label == "raw" else None)
            parts[name][label] = metrics(result)
            totals[label].append(result)
        grouped = defaultdict(list)
        for k, j in audit:
            p = frames[k][j]
            grouped[p["track"]].append((name, k, p))
        groups = sorted(grouped.values(), key=len, reverse=True)
        examples.extend(g[len(g)//2] for g in groups[:8])
    summary = {label:metrics(np.sum(vals, axis=0)) for label, vals in totals.items()}
    reference = load(TEAM / "검출재학습/영상시험_결과.json")["models"]["v4s"]["all"]
    assert all(summary["raw"][k] == reference[k] for k in ("tp","fp","fn","frames")), summary
    audit_sheet(examples)
    save("test_results.json", dict(params=params, overall=summary, segments=parts, review_tiles=len(examples)))
    print("test", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["calibrate", "evaluate"])
    step = parser.parse_args().step
    {"calibrate": calibrate, "evaluate": evaluate}[step]()
