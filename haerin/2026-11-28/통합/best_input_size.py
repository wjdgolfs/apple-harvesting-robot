"""Choose the team model's input size on validation photos before it is applied to the test photos (YOLO venv).

At the planned 640 input, best.pt (MinneApple, one class) matched none of the 36 annotated apples of the five demo
photos: it marked several apple-sized patches inside each large apple. MinneApple apples are small in the frame, while
these close-range photos show apples about 150 px across, so the model may need a smaller input to see whole apples.

Selection is done only on AmodalAppleSize validation photos: 24 photos, one tile per camera frame, fixed by SHA-256
order. Rule, fixed before the run: the input size with the most annotated apples matched at IoU >= 0.5 (summed over
the 24 photos); ties go to the higher mean IoU of the matches. The chosen size is then used once on the test photos.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "외곽선"))
from audit_contours import DATA, WEEK, binary_mask, score_image, summarize  # noqa: E402
from ultralytics import YOLO  # noqa: E402

SIZES = (160, 192, 224, 256, 288, 320, 384, 448, 512, 640, 1280)


def validation_photos(n):
    with ZipFile(DATA / "02-annotated_data_fuji.zip") as z:
        records = json.loads(z.read("02-annotated_data_fuji/gt_json/val/via_region_data_modal.json"))
    chosen, frames = [], set()
    for item in sorted(records.values(), key=lambda x: hashlib.sha256(("week13-best-imgsz-v1/" + x["filename"]).encode()).hexdigest()):
        frame = item["filename"].rsplit("_", 1)[0]
        if item["regions"] and frame not in frames and (DATA / "ripeness/val/images" / item["filename"]).is_file():
            frames.add(frame)
            chosen.append(item)
            if len(chosen) == n:
                return chosen
    raise ValueError(f"only {len(chosen)} validation photos")


def fragments(gt_masks, pred_masks, rows):
    """Unmatched detections lying mostly (> 50 % of their area) inside one annotated apple."""
    matched = {r["pred"] for r in rows if r["status"] == "matched"}
    count = 0
    for j, m in enumerate(pred_masks):
        if str(j) in matched:
            continue
        if any((m & g).sum() > 0.5 * m.sum() for g in gt_masks):
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=WEEK / "weights/minneapple_colab_epoch08_best.pt")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--device", default="0")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--out", type=Path, default=HERE / "best_입력크기_검증.json",
                        help="JSON report; the per-photo CSV is written next to it")
    args = parser.parse_args()
    photos = validation_photos(args.n)
    model = YOLO(str(args.weights))
    cv2.setNumThreads(1)
    loaded = []
    for item in photos:
        with Image.open(DATA / "ripeness/val/images" / item["filename"]) as source:
            rgb = np.array(source.convert("RGB"))
        truth = [dict(id=str(r["region_attributes"]["apple_ID"]),
                      polygon=list(map(list, zip(r["shape_attributes"]["all_points_x"], r["shape_attributes"]["all_points_y"]))))
                 for r in item["regions"].values()]
        loaded.append((item["filename"], rgb, truth, [binary_mask(t, rgb.shape[:2]) for t in truth]))
    results, per_photo = [], []
    for size in args.sizes:
        rows_all, frag = [], 0
        for name, rgb, truth, gt in loaded:
            out = model.predict(rgb[:, :, ::-1].copy(), imgsz=size, conf=0.25, retina_masks=True,
                                device=args.device, verbose=False)[0]
            pred = [] if out.masks is None else [m for m in out.masks.data.cpu().numpy().astype(bool) if m.any()]
            rows = score_image(name, truth, [dict(id=str(j)) for j in range(len(pred))], gt, pred)
            rows_all += rows
            frag += fragments(gt, pred, rows)
            s = summarize(rows)
            per_photo.append(dict(imgsz=size, image=name, gt=s["gt"], predictions=s["predictions"], matches=s["matches"]))
        s = summarize(rows_all)
        results.append(dict(imgsz=size, gt=s["gt"], predictions=s["predictions"], matches=s["matches"],
                            recall=s["matches"] / s["gt"], unmatched_predictions=s["unmatched_predictions"],
                            fragments_inside_apples=frag, matched_mean_iou=s["matched_mean_iou"],
                            matched_mean_boundary_f1=s["matched_mean_boundary_f1"]))
        print(results[-1], flush=True)
    chosen = max(results, key=lambda r: (r["matches"], r["matched_mean_iou"] or 0))
    report = dict(weights=args.weights.name, weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                  split="AmodalAppleSize val", photos=[p[0] for p in loaded], annotated_apples=results[0]["gt"],
                  conf=0.25, match_iou=0.5, rule="most matches, then higher mean IoU", chosen_imgsz=chosen["imgsz"],
                  sizes=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = HERE / "best_입력크기_사진별.csv" if args.out.name == "best_입력크기_검증.json" else args.out.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_photo[0]))
        writer.writeheader()
        writer.writerows(per_photo)
    print("chosen imgsz", chosen["imgsz"])


if __name__ == "__main__":
    main()
