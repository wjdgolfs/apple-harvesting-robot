"""Validate encoded clips and compare RGB points to held-out SAM 2 reference masks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from video_model import MARGIN, clearance, crop_mask, match_regions, reference_margins, rows_by_frame


def evaluate(work, outputs, name, labelled):
    predictions = rows_by_frame(work / "preds/v4s" / f"{name}.jsonl")
    meta = json.loads((work / "segments" / f"{name}.json").read_text())
    n,w,h = meta["frames"],meta["width"],meta["height"]
    video = cv2.VideoCapture(str(outputs / f"{name}.mp4"))
    reference = {}
    if labelled:
        with (work / "labels" / f"{name}.jsonl").open(encoding="utf-8") as stream:
            reference = {r["frame"]:r for r in map(json.loads,stream)}
    counts = Counter()
    jumps = []
    previous = {}
    with (outputs / f"{name}.jsonl").open(encoding="utf-8") as stream:
        for k, result in enumerate(map(json.loads,stream)):
            ok, frame = video.read()
            if not ok or frame.shape[:2] != (h+56,w) or result["frame"] != k:
                raise ValueError(f"Video and points out of sync at {name} {k}")
            pred_rows = predictions.get(k,[])
            regions = {r["track"]:crop_mask(r["contours"],(h,w)) for r in pred_rows}
            points = {a["track"]:a for a in result["apples"]}
            if set(points) != set(regions) or abs(result["time_s"]-k/meta["fps"]) > .01:
                raise ValueError(f"Frame metadata or track IDs differ at {name} {k}")
            counts["decoded_frames"] += 1
            for tid, a in points.items():
                if not a["xy_px"]:
                    continue
                x,y = a["xy_px"]
                (l,t), mask = regions[tid]
                if not (0 <= y-t < mask.shape[0] and 0 <= x-l < mask.shape[1] and mask[y-t,x-l]):
                    raise ValueError(f"Candidate outside its predicted mask at {name} {k} #{tid}")
                counts["all_issued"] += 1
            # New fruit entering after frame 30 of 126036 lacks reference masks.
            if not labelled or (name=="126036_t1" and k>=30):
                continue
            truth_rows = [a for a in reference[k]["apples"] if a["box"][2]-a["box"][0]>=24]
            truth = [crop_mask(a["contours"],(h,w)) for a in truth_rows]
            ids = [i for i,r in regions.items() if r is not None and r[1].shape[1]>=24]
            matches = match_regions([regions[i] for i in ids],truth)
            counts.update(scored_frames=1, reference_views=len(truth), matched_views=len(matches))
            counts["scored_issued"] += sum(bool(a["xy_px"]) for a in points.values())
            current = {}
            for i,j in matches.items():
                tid = ids[i]
                point = points[tid]["xy_px"]
                if not point:
                    continue
                (px,py), pred = regions[tid]
                best_y,best_x = np.unravel_index(clearance(pred).argmax(), pred.shape)
                margins = reference_margins(np.array([point,[px+best_x,py+best_y]]),truth[j])
                counts.update(issued_on_matched=1, center_inside=int(margins[0]>0),
                              passes_relative_margin=int(margins[0]>=MARGIN),
                              deepest_point_baseline_passes=int(margins[1]>=MARGIN))
                gid = truth_rows[j]["id"]
                origin,g = truth[j]
                position = (np.array(point) - origin) / np.maximum(1,np.array(g.shape[::-1])-1)
                current[gid] = tid,position
                if gid in previous:
                    old_id,old_position = previous[gid]
                    if old_id == tid:
                        jumps.append(float(np.linalg.norm(position-old_position)))
                    else:
                        counts["adjacent_issued_id_switches"] += 1
            previous = current
    has_extra, _ = video.read()
    video.release()
    if has_extra or counts["decoded_frames"] != n:
        raise ValueError(f"Missing or extra output frames in {name}")
    return dict(**counts, adjacent_same_id_views=len(jumps),
                median_step_in_reference_box=float(np.median(jumps)) if jumps else None,
                p90_step_in_reference_box=float(np.percentile(jumps,90)) if jumps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=Path("D:/Apple-harvest-data/13주차_실험/검출재학습"))
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    tests = ("91515_t1","47166_t1","90990_t1","126036_t1")
    reports = {s:evaluate(args.work,args.results,s,True) for s in tests}
    totals = {k:sum(row.get(k,0) for row in reports.values()) for k in
              ("scored_frames","reference_views","matched_views","scored_issued","issued_on_matched",
               "center_inside","passes_relative_margin","deepest_point_baseline_passes","adjacent_issued_id_switches")}
    demo = evaluate(args.work,args.results,"friend_t1",False)
    report = dict(test=reports, totals=totals, team_video=demo, reference_margin_fraction=MARGIN)
    args.out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(dict(totals=totals,team_video=demo)))


if __name__ == "__main__":
    main()
