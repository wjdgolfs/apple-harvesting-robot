"""Stage 2 (analysis venv): diameter from annotated, YOLO and refined outlines on 24 photos the size model never saw.

The demo's shape model (지름추정/shape_model.py) was fitted on every apple except those of the five demo photos, so
the apples of the 24 extra photos were in its training data. Here the same model recipe is refitted with every view
of those apples (and of the five demo photos) left out; each matched apple is then measured three times with the
demo's own measure_region: annotated visible outline, raw YOLOv8x-seg mask, RGB-refined mask. Errors are against the
calliper diameter (GT_diameter.txt). Apples are the unit for the intervals (bootstrap over apple IDs).
Ripeness decisions of the colour model are compared on the same outlines.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent  # haerin/2026-11-28
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))  # RGB-D archive, not in Git
sys.path.insert(0, str(WEEK / "통합데모_개선본"))
import demo  # noqa: E402  (the improved demo; shape_model.py's 'import demo' reuses it)
from detection_input import decode_rle, load_detections  # noqa: E402

SIZE_DIR = demo.BASE / "지름추정"
sys.path.insert(0, str(SIZE_DIR))
import evaluate_diameter as ev  # noqa: E402
import shape_model as sm  # noqa: E402

SOURCES = ("annotated", "raw", "refined")
KO = dict(annotated="사람 주석 윤곽", raw="YOLO 원래 윤곽", refined="YOLO 보정 윤곽")


def refit(zip_path, held_out):
    """shape_model.py's demo fit, with every view of the held-out apples removed."""
    everything = sm.build(zip_path, ev.load(SIZE_DIR / "results/instance_measurements.csv"))
    inside = [d for d in everything if not d["edge"] and not d["low"] and d["id"] not in held_out]
    usable = [d for d in everything if not d["low"] and d["id"] not in held_out]
    model = sm.make().fit(np.array([d["x"] for d in inside]), np.array([d["gt"] for d in inside]))
    edge_model = sm.make().fit(np.array([d["x"] + [float(d["edge"])] for d in usable]),
                               np.array([d["gt"] for d in usable]))
    saved = json.loads((SIZE_DIR / "results/shape_model.json").read_text(encoding="utf-8"))
    return dict(model=model, edge_model=edge_model, range_mm=saved["range_mm"],
                supplement_range_mm=saved["supplement_range_mm"]), len(inside), len(usable)


def iou_matches(truth, preds):
    """Greedy one-to-one matching by IoU >= 0.5, the rule of 외곽선/audit_contours.score_image."""
    candidates = []
    for i, a in enumerate(truth):
        for j, b in enumerate(preds):
            inter = (a & b).sum()
            if inter:
                candidates.append((inter / (a.sum() + b.sum() - inter), i, j))
    used_i, used_j, out = set(), set(), {}
    for iou, i, j in sorted(candidates, reverse=True):
        if iou < 0.5:
            break
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j); out[i] = (j, float(iou))
    return out


def measure(mask, depth, focal, settings):
    ys, xs = np.nonzero(mask)
    left, top = int(xs.min()), int(ys.min())
    crop = mask[top:ys.max() + 1, left:xs.max() + 1]
    window = depth[top:top + crop.shape[0], left:left + crop.shape[1]]
    return demo.measure_region(crop, left, top, window, depth.shape, focal, settings)


def mae_by_apple(rows, key, rng, draws=2000):
    """MAE over views, with a 95 % interval from resampling apple IDs."""
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(abs(r[key]))
    ids = list(by)
    if not ids:
        return None
    sums = np.array([sum(by[i]) for i in ids]); counts = np.array([len(by[i]) for i in ids])
    boot = []
    for _ in range(draws):
        pick = rng.integers(0, len(ids), len(ids))
        boot.append(sums[pick].sum() / counts[pick].sum())
    return dict(views=int(counts.sum()), apples=len(ids), mae_mm=float(sums.sum() / counts.sum()),
                ci95_mm=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def paired_difference(rows, a, b, rng, draws=2000):
    """Mean of |error b| - |error a| over views, interval by apple bootstrap."""
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(abs(r[b]) - abs(r[a]))
    ids = list(by)
    sums = np.array([sum(by[i]) for i in ids]); counts = np.array([len(by[i]) for i in ids])
    boot = [sums[p].sum() / counts[p].sum() for p in (rng.integers(0, len(ids), len(ids)) for _ in range(draws))]
    better = sum(abs(r[b]) < abs(r[a]) for r in rows)
    return dict(views=len(rows), apples=len(ids), mean_mm=float(sums.sum() / counts.sum()),
                ci95_mm=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                views_where_second_is_closer=int(better))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", type=Path, default=HERE / "검출마스크")
    parser.add_argument("--zip", type=Path, default=DATA / "02-annotated_data_fuji.zip")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    photos = json.loads((args.masks / "provenance.json").read_text(encoding="utf-8"))["photos"]
    settings = demo.load_settings()
    with ZipFile(args.zip) as z:
        polygons = {name: demo.dataset_detections(z, name) for name in photos}
        demo_ids = {str(d["id"]) for name in sm.DEMO_IMAGES for d in demo.dataset_detections(z, name)}
        calliper = demo.measure.table(z, "GT_diameter.txt")
        focal = demo.measure.table(z, "focal_length.txt")
        depths = {name: np.load(__import__("io").BytesIO(z.read(f"{demo.ZIP_ROOT}/depth_maps/{Path(name).stem}.npy")))
                  for name in photos}
    held_out = {str(d["id"]) for name in photos for d in polygons[name]} | demo_ids
    fitted, n_inside, n_usable = refit(args.zip, held_out)
    demo._SHAPE.clear(); demo._SHAPE.update(fitted)  # measure_region now uses the held-out refit
    ripeness = demo.Ripeness("color", "cpu", None, None, "week13")
    with (demo.BASE / "integration/results/linked_instances.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = {(r["filename"], r["apple_id"]): r["label"] for r in csv.DictReader(stream)}

    rows, missed = [], defaultdict(int)
    for name in photos:
        depth = depths[name]
        with Image.open(demo.find_image(DATA, name)) as source:
            rgb = source.convert("RGB")
        truth = []
        for p in polygons[name]:
            patch, (left, top) = demo.rasterize_geometry(p["polygon"], depth.shape)
            full = np.zeros(depth.shape, bool); full[top:top + patch.shape[0], left:left + patch.shape[1]] = patch
            truth.append(full)
        preds = {s: [decode_rle(d["segmentation"], depth.shape)
                     for d in load_detections(args.masks / s, name, rgb.size)] for s in ("raw", "refined")}
        matches = {s: iou_matches(truth, preds[s]) for s in preds}
        for i, apple in enumerate(polygons[name]):
            apple_id = str(apple["id"])
            row = dict(image=name, id=apple_id, calliper_mm=calliper.get(apple_id), label=labels.get((name, apple_id)))
            masks = dict(annotated=truth[i])
            for s in ("raw", "refined"):
                if i in matches[s]:
                    j, iou = matches[s][i]
                    masks[s] = preds[s][j]; row[f"{s}_iou"] = iou
                else:
                    missed[s] += 1
            scores = ripeness.region_scores([(rgb, m) for m in masks.values()])
            for (s, m), score in zip(masks.items(), scores):
                size = measure(m, depth, focal[name], settings)
                row[f"{s}_mm"] = size["diameter_mm"]
                row[f"{s}_confidence"] = size["confidence"]
                row[f"{s}_edge"] = size["edge"]
                row[f"{s}_rule_mm"] = size["diameter_estimate_mm"]
                row[f"{s}_ripeness"] = ripeness.decide(score)
                if row["calliper_mm"] is not None and size["diameter_mm"] is not None:
                    row[f"{s}_err"] = size["diameter_mm"] - row["calliper_mm"]
                if row["calliper_mm"] is not None and size["diameter_estimate_mm"] is not None:
                    row[f"{s}_rule_err"] = size["diameter_estimate_mm"] - row["calliper_mm"]
            rows.append(row)

    rng = np.random.default_rng(13)
    all3 = [r for r in rows if all(f"{s}_err" in r for s in SOURCES)]
    # the score of 지름추정 covers apples inside the photo; the annotated outline defines that group here
    inside = [r for r in all3 if r["annotated_confidence"] not in ("", "참고")]
    supplement = [r for r in all3 if r["annotated_confidence"] == "참고"]
    rule = [r for r in rows if all(f"{s}_rule_err" in r for s in SOURCES)]
    report = dict(
        purpose="YOLO-outline diameter re-check on photos whose apples the size model never saw",
        photos=len(photos), annotated_views=len(rows), annotated_apples=len({r["id"] for r in rows}),
        views_with_calliper=sum(r["calliper_mm"] is not None for r in rows),
        detector_missed=dict(missed),
        size_model_refit=dict(held_out_apples=len(held_out), inside_views=n_inside, edge_model_views=n_usable,
                              recipe="지름추정/shape_model.py make(), demo fit with the held-out apples removed"),
        matched_by_both_detectors_with_diameter=dict(views=len(all3), apples=len({r["id"] for r in all3})),
        mae={group: {s: mae_by_apple(subset, f"{s}_err", rng) for s in SOURCES}
             for group, subset in (("all", all3), ("inside_photo", inside), ("reference_edge_or_depth", supplement))},
        paired={group: dict(raw_minus_annotated=paired_difference(subset, "annotated_err", "raw_err", rng),
                            refined_minus_raw=paired_difference(subset, "raw_err", "refined_err", rng))
                for group, subset in (("all", all3), ("inside_photo", inside)) if subset},
        bias_mm={s: float(np.mean([r[f"{s}_err"] for r in all3])) for s in SOURCES},
        rule_longer_side_no_training=dict(
            note="긴 변 x 깊이 / 초점거리 x 1.042, no learned model; every matched view with depth",
            **{s: mae_by_apple(rule, f"{s}_rule_err", rng) for s in SOURCES}),
        confidence_changed_vs_annotated={s: sum(r[f"{s}_confidence"] != r["annotated_confidence"] for r in all3)
                                         for s in ("raw", "refined")},
        ripeness=dict(
            compared_views=len([r for r in rows if "raw_ripeness" in r and "refined_ripeness" in r]),
            changed_vs_annotated={s: sum(r[f"{s}_ripeness"] != r["annotated_ripeness"]
                                         for r in rows if f"{s}_ripeness" in r and "raw_ripeness" in r and "refined_ripeness" in r)
                                  for s in ("raw", "refined")},
            decisions={s: {k: sum(r[f"{s}_ripeness"] == k for r in rows if "raw_ripeness" in r and "refined_ripeness" in r)
                           for k in ("ripe", "hold", "unripe")} for s in SOURCES},
            labelled_views=sum(1 for r in rows if r["label"] and "raw_ripeness" in r and "refined_ripeness" in r),
            ripe_call_on_unripe_label={s: sum(r[f"{s}_ripeness"] == "ripe" and r["label"] == "unripe"
                                              for r in rows if r["label"] and "raw_ripeness" in r and "refined_ripeness" in r)
                                       for s in SOURCES},
            unripe_call_on_ripe_label={s: sum(r[f"{s}_ripeness"] == "unripe" and r["label"] == "ripe"
                                              for r in rows if r["label"] and "raw_ripeness" in r and "refined_ripeness" in r)
                                       for s in SOURCES}),
    )
    (args.out / "YOLO윤곽_지름_결과.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "YOLO윤곽_사과별_지름.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
