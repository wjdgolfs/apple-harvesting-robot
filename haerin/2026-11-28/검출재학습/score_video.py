"""Score detectors on the tracked ground truth of the TEST segments (analysis venv).

Predictions: 영상확인/track_ripeness.py run on segments/<test>_hq.mp4 (input 640, conf 0.25, full-resolution masks,
the same tracker as all video checks) into 검출재학습/preds/<model>/<test>.jsonl.
Ground truth: labels/<test>.jsonl (labels.py). Rules, fixed before any v4 result was seen:
- a prediction matches a ground-truth apple of the same frame at mask IoU >= 0.5 (Hungarian assignment);
- apples and predictions narrower than 24 px (2% of 1280) are not counted either way;
- a prediction with at least half of its area on an "ignore" blob is not counted either way.
Per frame: precision, recall, F1, mean IoU of matches, unmatched outlines per frame.
Over time: IDF1 (ground-truth apples vs predicted track numbers, one-to-one), number switches (a ground-truth apple
matched to a different track number than in its previous matched frame), gaps (a ground-truth apple missed for one or
more frames between two detected frames, per apple per second), and ripeness: the demo's colour model on the
predicted outline, compared with the same model on the ground-truth outline of the same apple and frame, and how often
the predicted decision changes along one apple.
"""
import importlib.util
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
BASE = WEEK.parent / "2026-11-16"
WORK = Path("D:/Apple-harvest-data/13주차_실험/검출재학습")
TESTS = ["91515_t1", "126036_t1", "47166_t1", "90990_t1"]
MODELS = sys.argv[1:] or ["v3", "multistage_only", "v4n", "v4s"]
MIN_W = 24
# 126036 pans quickly: apples entering after frame 0 have no label (labels.py prompts on frame 0 only), so only the
# first second is scored; the other three segments keep their labelled set for the whole 3 s (checked by eye)
LAST_FRAME = {"126036_t1": 30}
spec = importlib.util.spec_from_file_location("color_features", BASE / "익음도보강/color_features.py")
color = importlib.util.module_from_spec(spec); spec.loader.exec_module(color)
saved = pickle.load((BASE / "익음도보강/weights/ripeness_color_boosting.pkl").open("rb"))
assert saved["version"] == color.VERSION == 1
RIPE = saved["model"]
T_RIPE = json.loads((BASE / "익음도보강/results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]["color_boosting"]
T_UNRIPE = 0.54


def decide(s):
    return "ripe" if s >= T_RIPE else "unripe" if s < T_UNRIPE else "hold"


def raster(contours, h, w):
    m = np.zeros((h, w), np.uint8)
    for c in contours:
        cv2.fillPoly(m, [np.array(c, np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def frame_rgb(name, k):
    buf = np.fromfile(str(WORK / "frames" / name / f"{k:04d}.png"), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]


def score(model, name):
    meta = json.loads((WORK / "segments" / f"{name}.json").read_text(encoding="utf-8"))
    h, w, fps = meta["height"], meta["width"], meta["fps"]
    gt_rows = [json.loads(l) for l in (WORK / "labels" / f"{name}.jsonl").open(encoding="utf-8")]
    gt_rows = gt_rows[:LAST_FRAME.get(name, len(gt_rows))]
    preds = defaultdict(list)
    for l in (WORK / "preds" / model / f"{name}.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        preds[r["frame"]].append(r)
    tp = fp = fn = 0
    ious, pairs, gt_dets, pred_dets = [], [], 0, 0
    per_gt = defaultdict(list)  # gt id -> [(frame, pred track or None, pred decision, gt decision)]
    for row in gt_rows:
        k = row["frame"]
        rgb = frame_rgb(name, k)
        gts = [(a["id"], raster(a["contours"], h, w)) for a in row["apples"] if a["box"][2] - a["box"][0] >= MIN_W]
        tiny = [raster(a["contours"], h, w) for a in row["apples"] if a["box"][2] - a["box"][0] < MIN_W]
        ign = np.zeros((h, w), bool)
        for a in row["ignore"]:
            ign |= raster(a["contours"], h, w)
        ps = []
        for p in preds.get(k, []):
            m = raster(p["contours"], h, w)
            if m.sum() == 0:
                continue
            ps.append((p, m))
        iou = np.zeros((len(gts), len(ps)))
        for i, (_, g) in enumerate(gts):
            for j, (_, m) in enumerate(ps):
                inter = np.logical_and(g, m).sum()
                if inter:
                    iou[i, j] = inter / np.logical_or(g, m).sum()
        matched_g, matched_p = {}, set()
        if iou.size:
            gi, pj = linear_sum_assignment(-iou)
            for i, j in zip(gi, pj):
                if iou[i, j] >= 0.5:
                    matched_g[i] = j; matched_p.add(j)
        for j, (p, m) in enumerate(ps):
            if j in matched_p:
                continue
            small = p["box"][2] - p["box"][0] < MIN_W
            on_ignore = (np.logical_and(m, ign).sum() >= 0.5 * m.sum())
            on_tiny = any(np.logical_and(m, t).sum() >= 0.5 * m.sum() for t in tiny)
            if not (small or on_ignore or on_tiny):
                fp += 1; pred_dets += 1
        for i, (gid, g) in enumerate(gts):
            gt_dets += 1
            gdec = decide(RIPE.predict_proba(np.array([color.features(rgb[g])]))[0, 1])
            if i in matched_g:
                p = ps[matched_g[i]][0]
                tp += 1; pred_dets += 1; ious.append(iou[i, matched_g[i]])
                pdec = decide(RIPE.predict_proba(np.array([p["features"]]))[0, 1])
                per_gt[gid].append((k, p["track"], pdec, gdec))
            else:
                fn += 1
                per_gt[gid].append((k, None, None, gdec))
    # IDF1: one-to-one assignment of ground-truth apples to predicted track numbers maximising shared frames
    gids = sorted(per_gt)
    tids = sorted({t for v in per_gt.values() for _, t, _, _ in v if t is not None})
    co = np.zeros((len(gids), len(tids)))
    for a, g in enumerate(gids):
        for _, t, _, _ in per_gt[g]:
            if t is not None:
                co[a, tids.index(t)] += 1
    idtp = 0
    if co.size:
        r, c = linear_sum_assignment(-co)
        idtp = co[r, c].sum()
    switches = gaps = 0
    rip_agree = rip_total = changes = rip_frames = 0
    for g, v in per_gt.items():
        last, seen, missing = None, False, False
        decs = []
        for _, t, pdec, gdec in v:
            if t is None:
                missing = seen or missing
                continue
            if missing and seen:
                gaps += 1
            missing = False
            if last is not None and t != last:
                switches += 1
            last, seen = t, True
            decs.append(pdec)
            rip_total += 1; rip_agree += pdec == gdec
        changes += sum(a != b for a, b in zip(decs, decs[1:])); rip_frames += len(decs)
    n = len(gt_rows)
    seconds = n / fps
    gt_apples = len(per_gt)
    return dict(frames=n, gt_detections=gt_dets, tp=tp, fp=fp, fn=fn,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                mean_iou=float(np.mean(ious)) if ious else None, fp_per_frame=fp / max(n, 1),
                idf1=2 * idtp / max(gt_dets + pred_dets, 1), id_switches=switches,
                gaps_per_apple_second=gaps / max(gt_apples * seconds, 1e-9), gt_apples=gt_apples,
                ripeness_agreement_with_gt_outline=rip_agree / max(rip_total, 1),
                ripeness_changes_per_apple_second=changes / max(gt_apples * seconds, 1e-9))


def main():
    report = dict(rules=dict(match_iou=0.5, min_width_px=MIN_W, ignore_overlap=0.5, tests=TESTS), models={})
    for model in MODELS:
        if not (WORK / "preds" / model).exists():
            print("skip", model); continue
        per = {t: score(model, t) for t in TESTS}
        tot = {k: sum(p[k] for p in per.values()) for k in ("tp", "fp", "fn", "frames", "gt_detections")}
        tot.update(precision=tot["tp"] / max(tot["tp"] + tot["fp"], 1), recall=tot["tp"] / max(tot["tp"] + tot["fn"], 1),
                   f1=2 * tot["tp"] / max(2 * tot["tp"] + tot["fp"] + tot["fn"], 1), fp_per_frame=tot["fp"] / tot["frames"],
                   mean_idf1=float(np.mean([p["idf1"] for p in per.values()])),
                   id_switches=sum(p["id_switches"] for p in per.values()),
                   mean_gaps_per_apple_second=float(np.mean([p["gaps_per_apple_second"] for p in per.values()])),
                   ripeness_agreement_with_gt_outline=float(np.mean([p["ripeness_agreement_with_gt_outline"] for p in per.values()])))
        report["models"][model] = dict(segments=per, all=tot)
        print(model, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tot.items()})
        for t, p in per.items():
            print("   ", t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items() if k in
                             ("precision", "recall", "f1", "fp_per_frame", "idf1", "id_switches", "gaps_per_apple_second", "ripeness_agreement_with_gt_outline")})
    (HERE / "영상시험_결과.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
