"""Run a fixed, disjoint selection of RGB-D test frames with local COCO weights."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from audit_contours import DATA, EARLIER, WEEK, HERE, binary_mask, refine, summarize, score_image


def select_frames(records, reference_dir, n):
    excluded_frames, excluded_apples = set(), set()
    for p in reference_dir.glob("*_검출입력예시.json"):
        sample = json.loads(p.read_text(encoding="utf-8"))
        excluded_frames.add(sample["image"].rsplit("_", 1)[0])
        excluded_apples.update(str(v["id"]) for v in sample["instances"])
    selected, seen = [], set()
    for item in sorted(records.values(), key=lambda x: sha256(("week13-mask-audit-v1/"+x["filename"]).encode()).hexdigest()):
        name = item["filename"]
        frame = name.rsplit("_", 1)[0]
        regions = list(item["regions"].values())
        if not regions or frame in excluded_frames or frame in seen:
            continue
        if any(str(a["region_attributes"]["apple_ID"]) in excluded_apples for a in regions):
            continue
        if not (DATA/"ripeness/test/images"/name).is_file():
            continue
        seen.add(frame)
        selected.append(item)
        if len(selected) == n:
            return selected
    raise ValueError(f"Only {len(selected)} eligible, requested {n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=EARLIER/"통합데모/weights/yolov8x-seg.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--n", type=int, default=24)
    args = parser.parse_args()
    with ZipFile(DATA/"02-annotated_data_fuji.zip") as z:
        records = json.loads(z.read("02-annotated_data_fuji/gt_json/test/via_region_data_modal.json"))
    selected = select_frames(records, WEEK/"통합/주석윤곽", args.n)
    model = YOLO(str(args.weights))
    cv2.setNumThreads(1)
    all_rows, image_rows, apples = {"raw": [], "refined": []}, [], set()
    for item in selected:
        name = item["filename"]
        image = DATA/"ripeness/test/images"/name
        with Image.open(image) as original:
            rgb = np.array(original.convert("RGB"))
        regions = item["regions"].values()
        truth = [dict(id=str(a["region_attributes"]["apple_ID"]),
                      polygon=list(map(list,zip(a["shape_attributes"]["all_points_x"],
                                                a["shape_attributes"]["all_points_y"])))) for a in regions]
        apples.update(a["id"] for a in truth)
        gt = [binary_mask(a, rgb.shape[:2]) for a in truth]
        result = model.predict(rgb[:,:,::-1].copy(), imgsz=1280, classes=[47], conf=0.25, retina_masks=True,
                               device=args.device, verbose=False)[0]
        raw = [] if result.masks is None else list(result.masks.data.cpu().numpy().astype(bool))
        if any(a.shape != gt[0].shape or not a.any() for a in raw):
            raise ValueError("Invalid original-resolution mask")
        improved = [refine(rgb, a) for a in raw]
        det = [dict(id=str(i)) for i in range(len(raw))]
        for stage, masks in (("raw", raw), ("refined", improved)):
            rows = score_image(name, truth, det, gt, masks)
            all_rows[stage].extend(rows)
            image_rows.append(dict(image=name, stage=stage, **summarize(rows)))
        print(name, len(gt), len(raw), flush=True)
    report = dict(selection="week13-mask-audit-v1 SHA256 filename ordering; one tile per unused camera frame; exclude all GT fruit IDs of the earlier five tiles; nonempty GT on native test split.",
                  weights=args.weights.name, imgsz=1280, conf=0.25, cls=47, retina_masks=True,
                  native_size_px=[1300,1300], tolerance_px=2, match_iou=0.5,
                  photos=len(selected), annotated_unique_apples=len(apples), files=[r["filename"] for r in selected],
                  totals={k:summarize(vals) for k,vals in all_rows.items()}, per_image=image_rows)
    (HERE/"추가사진_실제추론_검증.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    rows=[dict(stage=k,**v) for k,vals in all_rows.items() for v in vals]
    with (HERE/"추가사진_사과별오차.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader();writer.writerows(rows)
    print(json.dumps(report["totals"]))


if __name__=="__main__":
    main()
