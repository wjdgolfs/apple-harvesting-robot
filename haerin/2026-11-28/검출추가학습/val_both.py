"""Validate detection weights on both validation splits with the same settings (YOLO venv).

MinneApple val: the team's fixed split (152 photos, 6,101 apples), rebuilt from the official detection.tar.gz with the
team's own conversion scripts; every mask and image matched the SHA-256 in splits/minneapple_v1/manifest.csv.
AmodalAppleSize val: 239 photos (813 apples) of build_dataset.py, with the evaluation-photo apples removed.
Settings: imgsz 640, Ultralytics defaults for validation (conf 0.001, IoU 0.7), one class.
"""
import argparse
import json
import os
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
SPLITS = {"MinneApple val": DATA / "minneapple_yolo_v1/data.yaml",
          "AmodalAppleSize val": DATA / "yolo_amodal_ft_v1/data.yaml",
          "Multi-Stage val": DATA / "yolo_multistage_v1/data.yaml"}  # 126 photos, 185 apples (build_multistage.py)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "검증분할_비교.json")
    parser.add_argument("--imgsz", type=int, default=640, help="model input size (입력크기/README.md compares 1280)")
    args = parser.parse_args()
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for weights in args.weights:
        rows = {}
        for split, yaml in SPLITS.items():
            m = YOLO(str(weights)).val(data=str(yaml), imgsz=args.imgsz, batch=8, device=0, workers=0, plots=False,
                                       verbose=False, project=str(HERE / "runs"), name="val", exist_ok=True)
            rows[split] = dict(box_precision=float(m.box.mp), box_recall=float(m.box.mr), box_map50=float(m.box.map50),
                               box_map50_95=float(m.box.map), mask_precision=float(m.seg.mp), mask_recall=float(m.seg.mr),
                               mask_map50=float(m.seg.map50), mask_map50_95=float(m.seg.map))
            print(weights.name, split, {k: round(v, 4) for k, v in rows[split].items()}, flush=True)
        report[weights.name] = rows
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
