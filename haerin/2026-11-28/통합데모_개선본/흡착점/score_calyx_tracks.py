"""Compare final video overlays with independent fruit boxes and visible-point annotations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from calyx_data import crop_window
from video_model import rows_by_frame

HERE = Path(__file__).resolve().parent


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return inter / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter)


def score_frame(refs, detections):
    ious = np.array([[overlap(r["box"], d["box"]) for d in detections] for r in refs]).reshape(len(refs), -1)
    # Maximize the number of matches above 0.5, then their overlap.
    rr, dd = linear_sum_assignment(ious + (ious >= .5) * (len(refs) + 1), maximize=True)
    matches = {i: j for i, j in zip(rr, dd) if ious[i, j] >= .5}
    rows = []
    for i, ref in enumerate(refs):
        det = detections[matches[i]] if i in matches else None
        xy = det["xy_px"] if det else None
        visible = ref["visible"]
        origin_x, origin_y, side = crop_window(ref["box"])
        hand = error = None
        if visible == "yes":
            hand = np.array([origin_x, origin_y]) + side * np.array(ref["xy_crop"])
            error = float(np.linalg.norm(hand - xy)) if xy else None
            status = ("missed" if xy is None else "located" if error <= side * .1 else "misplaced")
        elif visible == "no":
            status = "false_point" if xy else "withheld"
        else:
            status = "ambiguous_issued" if xy else "ambiguous_withheld"
        rows.append(dict(id=ref["id"], visible=visible, track=det["track"] if det else None,
                         box=ref["box"], xy_px=xy, reference_px=hand.tolist() if hand is not None else None,
                         error_px=error, status=status, gate=det["status"] if det else "no_matching_detection"))
    unmatched = set(range(len(detections))) - set(matches.values())
    return rows, sum(detections[i]["xy_px"] is not None for i in unmatched)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True, help="per-clip video output directory")
    args = p.parse_args()
    groups = defaultdict(list)
    for line in (HERE/"calyx_video_review.jsonl").read_text(encoding="utf-8").splitlines():
        ref = json.loads(line)
        clip, frame, _ = ref["id"].split("/")
        groups[(clip, int(frame))].append(ref)
    results, extra = [], 0
    for (clip, frame), refs in groups.items():
        rows = rows_by_frame(args.results/f"{clip}.jsonl", start=frame, stop=frame+1)
        scored, unmatched_points = score_frame(refs, rows.get(0, []))
        results.extend(scored)
        extra += unmatched_points
    report = dict(reviewed=len(results), counts=dict(Counter(r["status"] for r in results)),
                  unmatched_points_not_scored=extra, rows=results)
    (args.results/"video_review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
