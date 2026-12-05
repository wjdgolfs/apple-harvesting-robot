"""Ripe-apple demo copy (12/5): the team-mate-clip steps of video_results.py for one new scene (analysis venv).

  python demo_clip.py --select 292292_d1   stage 1 (after friend_clip.py): merge v4 small + nano, same filters
  (YOLO venv) python sam_outlines.py 292292_d1 --batch   stage 2
  python demo_clip.py --values 292292_d1   stage 3: 0.5 s rule, SAM outlines, values -> 사과별_지름_예상무게_영상.csv
Same code paths as video_results.select / compute_values; no ground truth, so no scoring.
"""
import csv
import json
import pickle
import sys
from collections import Counter

import numpy as np

import detect_more as dm
from detect_more import OUT, colour, fit_reference, load, merge, use, values
from video_results import MIN_FRAMES, apply_sam, long_tracks


def select(name):
    floor = load(OUT / "foreground_confirmed_results.json")["calibration"]["detail_floor"]
    merge(name)
    use("merged")
    frames, _, selected = dm.rf.process(name, floor, colour.features)
    meta = load(dm.WORK / "segments" / f"{name}.json")
    refs = load(OUT / "cache" / f"coco_{name}.json")
    selected = dm.corroborate(frames, selected, refs, meta["width"], meta["height"])
    selected = dm.recover(frames, selected, refs, name, floor, colour.features)
    selected = {k: [i for i in ids if frames[k][i].get("model") != "v4n" or frames[k][i]["conf"] >= dm.NANO_MIN_CONF]
                for k, ids in selected.items()}
    items = {str(k): [dict(track=int(frames[k][i]["track"]), box=[float(v) for v in frames[k][i]["box"]],
                           refined=[np.asarray(c).reshape(-1, 2).tolist() for c in frames[k][i]["refined"]])
                      for i in ids] for k, ids in selected.items() if ids}
    (OUT / "cache" / f"selected_{name}.json").write_text(json.dumps(items), encoding="utf-8")
    (OUT / "cache" / f"selected_frames_{name}.pkl").write_bytes(pickle.dumps({name: (frames, selected)}))
    print(name, sum(len(v) for v in items.values()), "selected detections in", len(frames), "frames")


def compute(name):
    ref = fit_reference()
    sam = json.loads((OUT / "cache" / f"sam_outlines_{name}.json").read_text(encoding="utf-8"))
    frames, selected = pickle.loads((OUT / "cache" / f"selected_frames_{name}.pkl").read_bytes())[name]
    before = sum(len(v) for v in selected.values())
    selected = long_tracks(frames, selected)
    print(name, "shown", before, "->", sum(len(v) for v in selected.values()), "after the", MIN_FRAMES, "frame rule")
    used, total = apply_sam(frames, selected, name, sam)
    rows = values(name, frames, selected, ref)
    path = OUT / "사과별_지름_예상무게_영상.csv"  # one file for all demo scenes; this scene's rows are replaced
    kept = []
    if path.exists():
        with path.open(encoding="utf-8-sig") as f:
            kept = [r for r in csv.DictReader(f) if r["source"] != name]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(kept)
        w.writerows(rows)
    apples = {r["id"]: r for r in rows}
    d = np.array([r["diameter_mm"] for r in apples.values()])
    per_frame = Counter(r["frame"] for r in rows)
    meta = load(dm.WORK / "segments" / f"{name}.json")
    summary = dict(scene=name, source=meta, frames=meta["frames"], apples_tracked=len(apples),
                   apples_per_frame_median=float(np.median([per_frame.get(k, 0) for k in range(meta["frames"])])),
                   ripeness=dict(Counter(r["ripeness"] for r in apples.values())),
                   diameter_mm_median=round(float(np.median(d)), 1) if len(d) else None,
                   sam_outlines_used=f"{used}/{total}")
    summary_path = OUT / "영상_결과요약.json"
    all_scenes = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if "scene" in all_scenes:  # older single-scene layout
        all_scenes = {all_scenes["scene"]: all_scenes}
    all_scenes[name] = summary
    summary_path.write_text(json.dumps(all_scenes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    {"--select": select, "--values": compute}[sys.argv[1]](sys.argv[2])
