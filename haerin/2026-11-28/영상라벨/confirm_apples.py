"""Cache general COCO apple predictions using the existing YOLO environment."""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "검출재학습/segments"
WEIGHTS = Path("C:/apple-harvest-vision/haerin/2026-11-16/통합데모/weights/yolov8x-seg.pt")


def main():
    model = YOLO(WEIGHTS)
    apple = next(i for i,n in model.names.items() if n == "apple")
    for meta_path in sorted(SOURCE.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["role"] not in ("test","val"):
            continue
        boxes = []
        video = cv2.VideoCapture(str(SOURCE / f"{meta_path.stem}_hq.mp4"))
        for _ in range(meta["frames"]):
            ok,bgr = video.read()
            if not ok:
                raise RuntimeError(f"Missing frame in {meta_path.stem}")
            r = model.predict(bgr, imgsz=640, conf=.25, classes=[apple], device=0, verbose=False)[0]
            boxes.append(r.boxes.xyxy.cpu().tolist())
        video.release()
        target = ROOT / "cache" / f"coco_{meta_path.stem}.json"
        target.write_text(json.dumps(boxes),encoding="utf-8")
        print(meta_path.stem, len(boxes), flush=True)


if __name__ == "__main__":
    main()
