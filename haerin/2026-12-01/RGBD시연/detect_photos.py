"""RGB-D photo demo, stage 1 (YOLO venv): pick the photos, run the detector, save hand-off JSON.

Photos: every AmodalAppleSize_RGB-D photo that shows at least one apple of the five demo photos, in shooting
order (_MG_<number>_<tile>). Those apples are held out twice, so their calliper comparison in stage 2 is fair:
- detector: 2026-11-28/검출추가학습/build_dataset.py drops every training photo that contains an apple of the 29
  evaluation photos (5 demo + 24 extra) or comes from the same camera frame; v4 reuses those three datasets
  (2026-11-28/검출재학습/build_dataset.py);
- diameter: 2026-11-16/지름추정/shape_model.py fits the demo's saved model on all apples except those of the five
  demo photos.
Other apples in the same photos are drawn too, but stage 2 leaves them out of the error numbers.

Masks are saved as original-pixel RLE (통합데모_개선본/detection_input.py), raw detector output (no GrabCut
refinement, as chosen in 2026-11-28/통합).

    python detect_photos.py                       # all photos, v4 small
    python detect_photos.py --max-photos 40       # 40 photos spread evenly over the sequence
Output: <out>/<photo stem>.json, <out>/provenance.json
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("APPLE_VISION_ROOT", HERE.parents[2]))
sys.path.insert(0, str(REPO / "haerin/2026-11-28/통합데모_개선본"))
from detection_input import encode_rle  # noqa: E402

ZIP_ROOT = "02-annotated_data_fuji"
DEMO = ("_MG_2669_18.png", "_MG_2724_16.png", "_MG_2756_08.png", "_MG_2765_14.png", "_MG_2800_19.png")


def photo_order(name):
    """_MG_2669_18.png -> (2669, 18); anything else sorts last by name."""
    parts = Path(name).stem.split("_")
    try:
        return int(parts[-2]), int(parts[-1]), name
    except (IndexError, ValueError):
        return 10 ** 9, 10 ** 9, name


def find_image(data_root, name):
    for split in ("test", "val", "train"):
        path = data_root / "ripeness" / split / "images" / name
        if path.is_file():
            return path
    return None


def pick_photos(data_root, max_photos):
    records = {}
    with ZipFile(data_root / "02-annotated_data_fuji.zip") as archive:
        for split in ("train", "val", "test"):
            for rec in json.loads(archive.read(f"{ZIP_ROOT}/gt_json/{split}/via_region_data_modal.json")).values():
                ids = {str(r["region_attributes"]["apple_ID"]) for r in rec["regions"].values()}
                records[rec["filename"]] = (split, ids)
    missing_demo = [n for n in DEMO if n not in records]
    if missing_demo:
        raise KeyError(f"Demo photos not in the annotations: {missing_demo}")
    held = set().union(*(records[n][1] for n in DEMO))
    photos = sorted((n for n, (_, ids) in records.items() if ids & held), key=photo_order)
    no_image = [n for n in photos if find_image(data_root, n) is None]
    photos = [n for n in photos if n not in no_image]
    if max_photos and len(photos) > max_photos:
        photos = [photos[i] for i in np.unique(np.linspace(0, len(photos) - 1, max_photos).round().astype(int))]
    return photos, held, records, no_image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("D:/Apple-harvest-data"))
    parser.add_argument("--weights", type=Path, default=REPO / "haerin/2026-11-28/weights/close_v4s.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-photos", type=int, default=0, help="0 = every photo of the held-out apples")
    parser.add_argument("--out", type=Path, default=HERE / "검출_v4s")
    args = parser.parse_args()

    photos, held, records, no_image = pick_photos(args.data_root, args.max_photos)
    print(f"{len(photos)} photos with {len(held)} held-out apples ({len(no_image)} without an RGB file)", flush=True)
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for n, name in enumerate(photos, 1):
        with Image.open(find_image(args.data_root, name)) as original:
            rgb = np.array(original.convert("RGB"))
        result = model.predict(rgb[:, :, ::-1].copy(), imgsz=args.imgsz, conf=args.conf, retina_masks=True,
                               device=args.device, verbose=False)[0]
        masks = [] if result.masks is None else list(result.masks.data.cpu().numpy().astype(bool))
        scores = [] if result.boxes is None else result.boxes.conf.cpu().numpy().tolist()
        if any(m.shape != rgb.shape[:2] for m in masks):
            raise ValueError(f"{name}: mask is not at the original resolution")
        instances = [dict(id=str(i), score=float(s), segmentation=encode_rle(m)) for i, (m, s) in enumerate(zip(masks, scores)) if m.any()]
        (args.out / f"{Path(name).stem}.json").write_text(json.dumps(dict(image=name, instances=instances)), encoding="utf-8")
        counts[name] = len(instances)
        if n % 10 == 0 or n == len(photos):
            print(f"{n}/{len(photos)} {name} {len(instances)} detections", flush=True)
    (args.out / "provenance.json").write_text(json.dumps(dict(
        weights=args.weights.name, weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        imgsz=args.imgsz, conf=args.conf, retina_masks=True, refinement="none (raw detector masks)",
        demo_photos=list(DEMO), held_out_apples=sorted(held), photos=photos,
        annotation_split={n: records[n][0] for n in photos}, detections=counts, photos_without_rgb=no_image,
        note="Held-out apples: not in the detector's training photos (검출추가학습/build_dataset.py) nor in the demo "
             "diameter model (지름추정/shape_model.py)."), ensure_ascii=False, indent=2), encoding="utf-8")
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
