"""Catch more apples: add v4 nano detections to v4 small, then run the same filters (analysis venv).

v4 small missed many small apples in crowded scenes (126036 recall 40% after the filters); v4 nano found more of them
on the video test. Per frame, a v4 nano detection is added when its box overlaps no v4 small box (IoU < 0.3), then
all boxes are re-tracked with 영상확인/track_apples.py associate. The filters of size_video.py are unchanged
(process -> corroborate -> recover, settings chosen earlier on the validation segments). Both sources are scored with
the same code on the validation and test ground truth.

The per-apple values are then fixed per track: an apple's size does not change within a 2-3 s clip, so each track
gets the median of its per-frame diameter estimates and its majority ripeness. Output:
detect_more_results.json, 사과별_지름_예상무게_v2.csv (same columns as the original CSV), cache/merged_<scene>.jsonl
"""
import csv
import importlib.util
import json
from collections import Counter, defaultdict

import numpy as np

import orchard_demo as od
import refine_foreground as rf
from orchard_demo import OUT, TEST, VAL, WORK, count, load, matches, metrics
from render_demo import MODEL_DIR, color_labels
from rgb_size_reference import fit_reference, shape
from size_video import DOMAIN, recover, weight
from refine_foreground import corroborate, local_mask

from collections import deque
from scipy.optimize import linear_sum_assignment


class ta:
    """overlaps and associate copied unchanged from 영상확인/track_apples.py (that file imports ultralytics)."""

    @staticmethod
    def overlaps(old, new):
        inter = np.maximum(0, np.minimum(old[:, None, 2:], new[None, :, 2:])
                           - np.maximum(old[:, None, :2], new[None, :, :2])).prod(2)
        area_old = (old[:, 2:] - old[:, :2]).prod(1)
        area_new = (new[:, 2:] - new[:, :2]).prod(1)
        return inter / np.maximum(1, area_old[:, None] + area_new - inter)

    @staticmethod
    def associate(tracks, boxes, frame, next_id):
        active = [k for k, v in tracks.items() if frame - v["frame"] <= 6]
        ids = [0] * len(boxes)
        if active and len(boxes):
            previous = np.stack([tracks[k]["box"] + tracks[k]["v"] * (frame - tracks[k]["frame"]) for k in active])
            iou = ta.overlaps(previous, boxes)
            rows, cols = linear_sum_assignment(np.where(iou >= .18, 1 - iou, 1000))
            for r, c in zip(rows, cols):
                if iou[r, c] >= .18:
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
                if frame - state["frame"] > 1:
                    state["trail"].clear()
            state.update(box=box, frame=frame)
            state["trail"].append(tuple(np.rint((box[:2] + box[2:]) / 2).astype(int)))
        return ids, next_id


spec = importlib.util.spec_from_file_location("colour", MODEL_DIR / "color_features.py")
colour = importlib.util.module_from_spec(spec); spec.loader.exec_module(colour)
ORIGINAL_RECORDS = od.records


def source(name, model):
    if name in VAL:
        return OUT / "cache" / (f"{name}.jsonl" if model == "v4s" else f"v4n_{name}.jsonl")
    return WORK / "preds" / model / f"{name}.jsonl"


def box_iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1)


def merge(name):
    per = {}
    for model in ("v4s", "v4n"):
        d = defaultdict(list)
        for line in source(name, model).read_text(encoding="utf-8").splitlines():
            r = json.loads(line); r["model"] = model; d[r["frame"]].append(r)
        per[model] = d
    meta = load(WORK / "segments" / f"{name}.json")
    tracks, next_id, out = {}, 1, []
    for k in range(meta["frames"]):
        rows = list(per["v4s"].get(k, []))
        for r in per["v4n"].get(k, []):
            if all(box_iou(r["box"], s["box"]) < .3 for s in rows):
                rows.append(r)
        boxes = np.array([r["box"] for r in rows], float).reshape(-1, 4)
        ids, next_id = ta.associate(tracks, boxes, k, next_id)
        for r, t in zip(rows, ids):
            r = dict(r); r["track"] = int(t); out.append(r)
    path = OUT / "cache" / f"merged_{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    return path


def use(model):
    """Point the unchanged pipeline (refine_foreground.process uses records) at a detection source."""
    def records(name, _model):
        if model == "v4s":
            return ORIGINAL_RECORDS(name, "v4s")
        frames = defaultdict(list)
        for line in (OUT / "cache" / f"merged_{name}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line); frames[r["frame"]].append(r)
        return frames
    rf.records = records
    od.records = records


EXPORT = "merged_strict"  # the variant whose values go into the CSV and video
NANO_MIN_CONF = 0.45  # v4 nano-only detections must pass the display threshold themselves (no rescue by recover)


def pipeline(name, floor, feat, strict=False):
    frames, _, selected = rf.process(name, floor, feat)
    meta = load(WORK / "segments" / f"{name}.json")
    refs = load(OUT / "cache" / f"coco_{name}.json")
    selected = corroborate(frames, selected, refs, meta["width"], meta["height"])
    selected = recover(frames, selected, refs, name, floor, feat)
    if strict:
        selected = {k: [i for i in ids if frames[k][i].get("model") != "v4n" or frames[k][i]["conf"] >= NANO_MIN_CONF]
                    for k, ids in selected.items()}
    return frames, selected, count(matches(name, frames, "refined"), selected)


def values(name, frames, selected, ref):
    model, report = ref
    meta = load(WORK / "segments" / f"{name}.json")
    keys = [(k, i) for k, ids in selected.items() for i in ids]
    decisions = color_labels(frames, selected)
    samples = []
    for k, i in keys:
        _, m = local_mask(frames[k][i]["refined"], (meta["height"], meta["width"]), 0)
        samples.append(list(frames[k][i]["features"]) + shape(m.shape[1], m.shape[0], int(m.sum())))
    pred = model.predict(samples) if samples else []
    by_track = defaultdict(list)
    for (k, i), d in zip(keys, pred):
        by_track[frames[k][i]["track"]].append((d, decisions[k, i]))
    fixed = {t: (float(np.median([d for d, _ in v])), Counter(r for _, r in v).most_common(1)[0][0]) for t, v in by_track.items()}
    rows = []
    for k, i in keys:
        t = frames[k][i]["track"]
        d, rip = fixed[t]
        lo, hi = max(1, d - report["val_band_mm"]), d + report["val_band_mm"]
        rows.append(dict(source=name, frame=k, id=t, method="RGB_Fuji_appearance", ripeness=rip, diameter_mm=d,
                         diameter_low=lo, diameter_high=hi, weight_g=weight(d), weight_from_low_d=weight(lo),
                         weight_from_high_d=weight(hi), extrapolated=not DOMAIN[0] <= d <= DOMAIN[1]))
    return sorted(rows, key=lambda r: (r["frame"], r["id"]))


def main():
    ref = fit_reference()
    floor = load(OUT / "foreground_confirmed_results.json")["calibration"]["detail_floor"]
    for name in VAL + TEST:
        merge(name)
    report, export = {}, []
    for model in ("v4s", "merged", "merged_strict"):
        use("v4s" if model == "v4s" else "merged")
        report[model] = {"per_scene": {}}
        for split, names in (("validation", VAL), ("test", TEST)):
            total = []
            for name in names:
                feat = colour.features if (name in TEST and model == EXPORT) else None
                frames, selected, counts = pipeline(name, floor, feat, strict=model == "merged_strict")
                report[model]["per_scene"][name] = metrics(counts)
                total.append(counts)
                if feat:
                    export += values(name, frames, selected, ref)
                print(model, name, metrics(counts), flush=True)
            report[model][split] = metrics(np.sum(total, axis=0))
        print(model, "test", report[model]["test"], flush=True)
    od.records = rf.records = ORIGINAL_RECORDS
    with (OUT / "사과별_지름_예상무게.csv").open(encoding="utf-8-sig") as f:
        rgbd = [r for r in csv.DictReader(f) if r["method"] != "RGB_Fuji_appearance"]
    with (OUT / "사과별_지름_예상무게_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(export[0]))
        w.writeheader(); w.writerows(export); w.writerows(rgbd)
    (OUT / "detect_more_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def export_selected():
    """Stage 1 for SAM outlines: run the EXPORT variant once on the test scenes and keep frames + selection."""
    import pickle
    floor = load(OUT / "foreground_confirmed_results.json")["calibration"]["detail_floor"]
    use("merged")
    keep = {}
    for name in TEST:
        frames, selected, _ = pipeline(name, floor, colour.features, strict=EXPORT == "merged_strict")
        keep[name] = (frames, selected)
        items = {str(k): [dict(track=int(frames[k][i]["track"]), box=[float(v) for v in frames[k][i]["box"]],
                               refined=[np.asarray(c).reshape(-1, 2).tolist() for c in frames[k][i]["refined"]])
                          for i in ids] for k, ids in selected.items() if ids}
        (OUT / "cache" / f"selected_{name}.json").write_text(json.dumps(items), encoding="utf-8")
        print(name, sum(len(v) for v in items.values()), "selected detections", flush=True)
    (OUT / "cache" / "selected_frames.pkl").write_bytes(pickle.dumps(keep))
    od.records = rf.records = ORIGINAL_RECORDS


def values_with_sam():
    """Stage 3: replace each selected outline by its SAM 2 outline (sam_outlines.py), recompute the colour features
    on the new pixels, then the per-apple values exactly as values() does."""
    import pickle
    from refine_foreground import image_at
    ref = fit_reference()
    sam = json.loads((OUT / "cache" / "sam_outlines.json").read_text(encoding="utf-8"))
    keep = pickle.loads((OUT / "cache" / "selected_frames.pkl").read_bytes())
    export, used, total = [], 0, 0
    for name in TEST:
        frames, selected = keep[name]
        for k, ids in selected.items():
            if not ids:
                continue
            bgr = None
            for i in ids:
                p = frames[k][i]
                total += 1
                key = f"{name}/{k}/{int(p['track'])}"
                if key not in sam:
                    continue
                used += 1
                p["refined"] = [np.asarray(c, np.int32).reshape(-1, 2) for c in sam[key]]
                if bgr is None:
                    bgr = image_at(name, k)
                (x, y), m = local_mask(p["refined"], bgr.shape, 0)
                p["features"] = colour.features(bgr[y:y + m.shape[0], x:x + m.shape[1]][m > 0, ::-1])
        export += values(name, frames, selected, ref)
    with (OUT / "사과별_지름_예상무게.csv").open(encoding="utf-8-sig") as f:
        rgbd = [r for r in csv.DictReader(f) if r["method"] != "RGB_Fuji_appearance"]
    with (OUT / "사과별_지름_예상무게_v3.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(export[0]))
        w.writeheader(); w.writerows(export); w.writerows(rgbd)
    print("SAM outlines used for", used, "of", total, "selected detections")


if __name__ == "__main__":
    import sys
    if "--export-selected" in sys.argv:
        export_selected()
    elif "--values-with-sam" in sys.argv:
        values_with_sam()
    else:
        main()
