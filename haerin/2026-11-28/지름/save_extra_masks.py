"""Stage 1 (YOLO venv): save raw and RGB-refined YOLO segmentation masks in the hand-off format.

--photos extra: the 24 extra test photos of 외곽선/check_extra_frames.py (same selection, checked against its JSON).
--photos demo: the five demo photos used for every integrated comparison so far.
Masks are written as exact column-major RLE at the original 1300 x 1300 pixels (통합데모_개선본/detection_input.py),
so stage 2 (heldout_diameter.py) and 통합데모_개선본/compare_detections.py read them with the demo's own validator.

The defaults reproduce the stored COCO run (yolov8x-seg, imgsz 1280, COCO class 47 'apple'). For the team model:
    --weights best.pt --imgsz 640 --classes all --out 검출마스크_best
"""
import argparse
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
from audit_contours import DATA, EARLIER, WEEK, refine  # noqa: E402
from check_extra_frames import select_frames  # noqa: E402
from detection_input import encode_rle  # noqa: E402  (path added by audit_contours)
from ultralytics import YOLO  # noqa: E402

DEMO_PHOTOS = ("_MG_2669_18.png", "_MG_2724_16.png", "_MG_2756_08.png", "_MG_2765_14.png", "_MG_2800_19.png")


def photo_list(kind, n):
    if kind == "demo":
        return list(DEMO_PHOTOS)
    with ZipFile(DATA / "02-annotated_data_fuji.zip") as z:
        records = json.loads(z.read("02-annotated_data_fuji/gt_json/test/via_region_data_modal.json"))
    names = [r["filename"] for r in select_frames(records, WEEK / "통합/주석윤곽", n)]
    expected = json.loads((HERE.parent / "외곽선/추가사진_실제추론_검증.json").read_text(encoding="utf-8"))["files"]
    if n == len(expected) and names != expected:
        raise ValueError("Photo selection differs from 외곽선/추가사진_실제추론_검증.json")
    return names


def find_image(name):
    for split in ("test", "val", "train"):
        path = DATA / "ripeness" / split / "images" / name
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path,
                        default=EARLIER / "통합데모/weights/yolov8x-seg.pt")
    parser.add_argument("--photos", choices=("extra", "demo"), default="extra")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--classes", default="47", help="comma-separated class ids, or 'all' for a one-class model")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--out", type=Path, default=HERE / "검출마스크")
    args = parser.parse_args()
    classes = None if args.classes == "all" else [int(c) for c in args.classes.split(",")]
    photos = photo_list(args.photos, args.n)
    model = YOLO(str(args.weights))
    cv2.setNumThreads(1)
    for stage in ("raw", "refined"):
        (args.out / stage).mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in photos:
        with Image.open(find_image(name)) as original:
            rgb = np.array(original.convert("RGB"))
        result = model.predict(rgb[:, :, ::-1].copy(), imgsz=args.imgsz, classes=classes, conf=args.conf,
                               retina_masks=True, device=args.device, verbose=False)[0]
        raw = [] if result.masks is None else list(result.masks.data.cpu().numpy().astype(bool))
        scores = [] if result.boxes is None else result.boxes.conf.cpu().numpy().tolist()
        if any(m.shape != rgb.shape[:2] for m in raw):
            raise ValueError(f"{name}: mask is not at the original resolution")
        for stage, masks in (("raw", raw), ("refined", [refine(rgb, m) if m.any() else m for m in raw])):
            instances = [dict(id=str(i), score=float(s), segmentation=encode_rle(m))
                         for i, (m, s) in enumerate(zip(masks, scores)) if m.any()]
            (args.out / stage / f"{Path(name).stem}.json").write_text(
                json.dumps(dict(image=name, instances=instances)), encoding="utf-8")
        counts[name] = len(raw)
        print(name, len(raw), flush=True)
    (args.out / "provenance.json").write_text(json.dumps(dict(
        weights=args.weights.name, weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        imgsz=args.imgsz, classes=classes, conf=args.conf, retina_masks=True,
        refinement="외곽선/audit_contours.py refine (GrabCut seeded by the predicted mask)",
        photos=photos, detections=counts), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
