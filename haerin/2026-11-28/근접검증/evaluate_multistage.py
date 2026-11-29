"""Close-range check on the Multi-Stage Apple v4 test split (YOLO venv).

The deck's plan asked for a close-range check of the team detector on Multi-Stage Apple. This dataset (Mendeley Data,
doi 10.17632/gfcmdbvw65.4, archive dataset-20260508.zip, SHA-256 049591af…de147ce as published) photographs Fuji and
Gala apples near the camera, with instance polygons and a growth-stage label per apple. The test split (test_resize,
239 photos of 640 x 480, 409 apples) was not used for any training or choice here.

Method (as first written in the other session's D:\\Apple-harvest-data\\13주차_실험\\근접검증, kept unchanged): predict at
imgsz 640, confidence 0.25, masks at the original resolution; one-to-one Hungarian matching at mask IoU >= 0.5.
Apples are also grouped by the width of their annotated box as a share of the frame width, the closest proxy for
distance (no distance is recorded): < 10 %, 10-25 %, >= 25 %.

Leakage in the published splits: the train split holds brightness/noise copies of photos (244 files named
<photo>_brightness.jpg / <photo>_noise.jpg), and some test photos are such originals or near-identical frames. A test
photo counts as 'clean' only if no train/val file shares its base name and its 16 x 16 difference hash is more than
30 of 256 bits from every train/val photo (unrelated photos: median 127). joint_ft_v3, trained on the Multi-Stage
train split, must be judged on the clean photos; the other models never saw Multi-Stage, so both scores apply to them.
"""
import argparse
import csv
import io
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
ROOT = "dataset-20260508"
SIZE_GROUPS = (("width < 10%", 0, .10), ("width 10-25%", .10, .25), ("width >= 25%", .25, 9))
CLEAN_MIN_BITS = 30


def dhash(raw, n=16):
    gray = Image.open(io.BytesIO(raw)).convert("L").resize((n + 1, n), Image.Resampling.LANCZOS)
    a = np.asarray(gray, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def clean_test_photos(archive):
    """{test file name: (clean, nearest train/val Hamming distance in bits)}"""
    seen, hashes = set(), []
    for split in ("train", "val"):
        for item in json.loads(archive.read(f"{ROOT}/{split}_resize.json")).values():
            name = item["filename"]
            seen.add(re.sub(r"_(brightness|noise)(?=\.jpg$)", "", name))
            hashes.append(dhash(archive.read(f"{ROOT}/{split}_resize/{name}")))
    known = np.stack(hashes)
    out = {}
    for item in json.loads(archive.read(f"{ROOT}/test_resize.json")).values():
        name = item["filename"]
        distance = int((known != dhash(archive.read(f"{ROOT}/test_resize/{name}"))).sum(1).min())
        out[name] = (name not in seen and distance > CLEAN_MIN_BITS, distance)
    return out


def summarize(totals, ious):
    return dict(recall=totals["matched"] / totals["ground_truth"] if totals["ground_truth"] else None,
                matched=f"{totals['matched']}/{totals['ground_truth']}", photos=totals["images"],
                matched_mean_iou=float(np.mean(ious)) if ious else None,
                unmatched_predictions=totals["predictions"] - totals["matched"],
                by_group={g[:-len("_matched")]: f"{totals[g]}/{totals[g[:-len('_matched')] + '_total']}"
                          for g in sorted(totals) if g.endswith("_matched") and g != "matched"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", type=Path, nargs="+")
    parser.add_argument("--archive", type=Path, default=DATA / "multistage_apple_v4/dataset-20260508.zip")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640, help="model input size (입력크기/README.md compares 1280)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "근접검증_결과.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else dict(
        source="https://doi.org/10.17632/gfcmdbvw65.4", archive=args.archive.name, split="test_resize (640 x 480)",
        input=args.imgsz, confidence=.25, mask_iou=.5, size_proxy="annotated box width / frame width; distance not recorded",
        clean_rule=f"no train/val file with the same base name and difference hash > {CLEAN_MIN_BITS}/256 bits from all train/val photos",
        results={})
    with zipfile.ZipFile(args.archive) as archive:
        labels = json.loads(archive.read(f"{ROOT}/test_resize.json"))
        clean = clean_test_photos(archive)
        report["clean_photos"] = sum(c for c, _ in clean.values())
        images = {item["filename"]: cv2.imdecode(np.frombuffer(archive.read(f"{ROOT}/test_resize/{item['filename']}"), np.uint8),
                                                 cv2.IMREAD_COLOR) for item in labels.values()}
        for weights in args.weights:
            model = YOLO(str(weights))
            if len(model.names) != 1:
                raise ValueError("Expected the single-class apple detector")
            totals = {"all": Counter(), "clean": Counter()}
            ious = {"all": [], "clean": []}
            with (args.out / f"{weights.stem}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image", "stage_annotation", "gt_width_fraction", "mask_iou_if_matched",
                                 "clean_photo", "nearest_train_val_bits"])
                for item in labels.values():
                    name = item["filename"]
                    img = images[name]
                    h, w = img.shape[:2]
                    is_clean, distance = clean[name]
                    scopes = ("all", "clean") if is_clean else ("all",)
                    targets = []
                    for region in item["regions"]:
                        shape = region["shape_attributes"]
                        if "all_points_x" not in shape:
                            for s in scopes:
                                totals[s]["missing_polygon"] += 1
                            continue
                        points = np.column_stack((shape["all_points_x"], shape["all_points_y"])).astype(np.int32)
                        mask = np.zeros((h, w), np.uint8)
                        cv2.fillPoly(mask, [points], 1)
                        targets.append((region["region_attributes"].get("name", "unknown"), cv2.boundingRect(points)[2] / w, mask))
                    pred = model.predict(img, imgsz=args.imgsz, conf=.25, retina_masks=True, device=args.device, verbose=False)[0]
                    masks = pred.masks.data.cpu().numpy().astype("uint8") if pred.masks is not None else []
                    scores = np.zeros((len(targets), len(masks)))
                    for row, (_, _, gt) in enumerate(targets):
                        for col, mask in enumerate(masks):
                            inter = cv2.countNonZero(cv2.bitwise_and(gt, mask))
                            scores[row, col] = inter / max(1, cv2.countNonZero(gt) + cv2.countNonZero(mask) - inter)
                    rows, cols = linear_sum_assignment(np.where(scores >= .5, 1 - scores, 1000))
                    hits = {i: scores[i, j] for i, j in zip(rows, cols) if scores[i, j] >= .5}
                    for s in scopes:
                        ious[s] += list(hits.values())
                        totals[s].update(images=1, ground_truth=len(targets), matched=len(hits), predictions=len(masks))
                    for i, (stage, fraction, _) in enumerate(targets):
                        size = next(g for g, low, high in SIZE_GROUPS if low <= fraction < high)
                        for s in scopes:
                            for group in (stage, size):
                                totals[s][group + "_total"] += 1
                                totals[s][group + "_matched"] += int(i in hits)
                        writer.writerow([name, stage, round(fraction, 4), round(hits[i], 4) if i in hits else "",
                                         int(is_clean), distance])
            report["results"][weights.name] = {s: dict(summary=summarize(totals[s], ious[s]), totals=dict(totals[s]))
                                               for s in ("all", "clean")}
            print(weights.name, json.dumps({s: report["results"][weights.name][s]["summary"] for s in ("all", "clean")},
                                           ensure_ascii=False), flush=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
