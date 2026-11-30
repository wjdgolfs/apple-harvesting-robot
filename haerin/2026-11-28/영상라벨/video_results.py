"""Results from videos only (analysis venv): the four Pixabay test scenes + the team-mate's clip (friend_t1).
The RGB-D photos are left out. Uses detect_more.py unchanged (v4 small + v4 nano, same filters, nano-only >= 0.45).

  python video_results.py --select   stage 1: select apples in friend_t1 (test scenes come from detect_more)
  (YOLO venv) python sam_outlines.py 91515_t1 126036_t1 47166_t1 90990_t1 friend_t1 --batch   stage 2: SAM 2
  python video_results.py --values   stage 3: values on SAM outlines for all five scenes + per-scene summary
Output: 사과별_지름_예상무게_영상.csv, 영상_결과요약.json
"""
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

import detect_more as dm
from detect_more import OUT, TEST, colour, fit_reference, load, local_mask, merge, pipeline, use, values
from refine_foreground import image_at

FRIEND = "friend_t1"
SCENES = TEST + (FRIEND,)
# Background guard (fp_audit.py): false outlines on the test scenes lived a median 9 frames, correct ones 72.
# A track is shown only if it is kept in at least this many frames of the clip (about half a second; the video is
# recorded, so the whole clip is known). Test: precision 97.3 -> 99.5%, recall 66.6 -> 64.7%, false outlines 29 -> 5.
MIN_FRAMES = 15


def long_tracks(frames, selected):
    life = Counter(frames[k][i]["track"] for k, ids in selected.items() for i in ids)
    return {k: [i for i in ids if life[frames[k][i]["track"]] >= MIN_FRAMES] for k, ids in selected.items()}


def select():
    floor = load(OUT / "foreground_confirmed_results.json")["calibration"]["detail_floor"]
    merge(FRIEND)
    use("merged")
    # same steps as detect_more.pipeline without the scoring (this clip has no ground truth)
    frames, _, selected = dm.rf.process(FRIEND, floor, colour.features)
    meta = load(dm.WORK / "segments" / f"{FRIEND}.json")
    refs = load(OUT / "cache" / f"coco_{FRIEND}.json")
    selected = dm.corroborate(frames, selected, refs, meta["width"], meta["height"])
    selected = dm.recover(frames, selected, refs, FRIEND, floor, colour.features)
    if dm.EXPORT == "merged_strict":
        selected = {k: [i for i in ids if frames[k][i].get("model") != "v4n" or frames[k][i]["conf"] >= dm.NANO_MIN_CONF]
                    for k, ids in selected.items()}
    items = {str(k): [dict(track=int(frames[k][i]["track"]), box=[float(v) for v in frames[k][i]["box"]],
                           refined=[np.asarray(c).reshape(-1, 2).tolist() for c in frames[k][i]["refined"]])
                      for i in ids] for k, ids in selected.items() if ids}
    (OUT / "cache" / f"selected_{FRIEND}.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "cache" / f"selected_frames_{FRIEND}.pkl").write_bytes(pickle.dumps({FRIEND: (frames, selected)}))
    print(FRIEND, sum(len(v) for v in items.values()), "selected detections in", len(frames), "frames")


def apply_sam(frames, selected, name, sam):
    used = total = 0
    for k, ids in selected.items():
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
    return used, total


def compute_values():
    ref = fit_reference()
    sam = {}
    for f in [f"sam_outlines_{n}.json" for n in SCENES]:  # sam_outlines.py <scene> --batch, one SAM pass per frame
        sam.update(json.loads((OUT / "cache" / f).read_text(encoding="utf-8")))
    keep = pickle.loads((OUT / "cache" / "selected_frames.pkl").read_bytes())
    keep.update(pickle.loads((OUT / "cache" / f"selected_frames_{FRIEND}.pkl").read_bytes()))
    export, summary, scores = [], {}, {}
    for name in SCENES:
        frames, selected = keep[name]
        before = sum(len(v) for v in selected.values())
        if name in TEST:
            scores[name] = dict(before=dm.metrics(dm.count(dm.matches(name, frames, "refined"), selected)))
        selected = long_tracks(frames, selected)
        if name in TEST:
            scores[name]["after"] = dm.metrics(dm.count(dm.matches(name, frames, "refined"), selected))
        print(name, "shown", before, "->", sum(len(v) for v in selected.values()), "after the", MIN_FRAMES, "frame rule", flush=True)
        used, total = apply_sam(frames, selected, name, sam)
        rows = values(name, frames, selected, ref)
        export += rows
        apples = {}
        for r in rows:
            apples[r["id"]] = r
        meta = load(dm.WORK / "segments" / f"{name}.json")
        d = np.array([r["diameter_mm"] for r in apples.values()]) if apples else np.zeros(0)
        g = np.array([r["weight_g"] for r in apples.values()]) if apples else np.zeros(0)
        per_frame = Counter(r["frame"] for r in rows)
        summary[name] = dict(
            seconds=round(meta["frames"] / meta["fps"], 1), frames=meta["frames"], apples_tracked=len(apples),
            apples_per_frame_median=float(np.median([per_frame.get(k, 0) for k in range(meta["frames"])])),
            ripeness=dict(Counter(r["ripeness"] for r in apples.values())),
            diameter_mm_median=round(float(np.median(d)), 1) if len(d) else None,
            diameter_mm_range=[round(float(d.min()), 1), round(float(d.max()), 1)] if len(d) else None,
            weight_g_median=round(float(np.median(g)), 1) if len(g) else None,
            weight_g_range=[round(float(g.min()), 1), round(float(g.max()), 1)] if len(g) else None,
            outside_weight_formula=int(sum(r["extrapolated"] for r in apples.values())),
            sam_outlines_used=f"{used}/{total}")
        print(name, summary[name], flush=True)
    with (OUT / "사과별_지름_예상무게_영상.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(export[0]))
        w.writeheader(); w.writerows(export)
    tot = {s: np.sum([dm.count(dm.matches(n, keep[n][0], "refined"), keep[n][1] if s == "before" else long_tracks(*keep[n]))
                      for n in TEST], axis=0) for s in ("before", "after")}
    test = {s: dm.metrics(v) for s, v in tot.items()}
    print("test before", test["before"]); print("test after ", test["after"])
    (OUT / "영상_결과요약.json").write_text(json.dumps(dict(
        note="videos only; diameter from RGB colour/shape (Fuji reference, no depth); weight = Fuji formula of that diameter; "
             "one value per tracked apple (median over its frames), ripeness = majority over its frames",
        min_frames=MIN_FRAMES, test_scores=dict(all=test, per_scene=scores), scenes=summary), ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    if "--select" in sys.argv:
        select()
    elif "--values" in sys.argv:
        compute_values()
