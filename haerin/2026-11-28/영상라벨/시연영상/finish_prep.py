"""Finish prep_clip.py's last two steps for a scene whose run was stopped after v4s (12/10): v4n tracks, COCO boxes."""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
name = sys.argv[1]
WORK = Path(r"D:\Apple-harvest-data\13주차_실험\검출재학습")
HERE = Path(r"D:\Apple-harvest-data\13주차_실험\과수원_후처리_익음영상")
TEAM = Path("C:/apple-harvest-vision/haerin/2026-11-28")
COCO = Path("C:/apple-harvest-vision/haerin/2026-11-16/통합데모/weights/yolov8x-seg.pt")
n = json.loads((WORK / "segments" / f"{name}.json").read_text(encoding="utf-8"))["frames"]
hq = WORK / "segments" / f"{name}_hq.mp4"
subprocess.run([sys.executable, "-X", "utf8", "-B", str(TEAM / "영상확인/track_ripeness.py"), str(hq),
                str(TEAM / "weights/close_v4n.pt"), str(WORK / "preds/v4n" / f"{name}.jsonl"), "--imgsz", "640"],
               check=True, cwd=str(TEAM / "영상확인"), stdin=subprocess.DEVNULL)
from ultralytics import YOLO
yolo = YOLO(str(COCO))
apple = next(i for i, nm in yolo.names.items() if nm == "apple")
boxes = []
for k in range(n):
    bgr = cv2.imdecode(np.fromfile(str(WORK / "frames" / name / f"{k:04d}.png"), np.uint8), cv2.IMREAD_COLOR)
    boxes.append(yolo.predict(bgr, imgsz=640, conf=.25, classes=[apple], device=0, verbose=False)[0].boxes.xyxy.cpu().tolist())
(HERE / "cache" / f"coco_{name}.json").write_text(json.dumps(boxes), encoding="utf-8")
print(name, "ready")
