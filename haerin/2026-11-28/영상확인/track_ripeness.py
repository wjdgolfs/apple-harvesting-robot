"""Stage 1 (YOLO venv): track apples with v3 using full-resolution masks; save each detection's outline and the
31 colour features of the ripeness model (익음도보강/color_features.py), one JSON line per detection.

Same frame size, input size (640), confidence (0.25) and track association as track_apples.py; the only change is
retina_masks=True, the setting of every still-photo evaluation in haerin/2026-11-28.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
D = DATA / "13주차_실험/움직이는사과"  # internet clips, source and licence not recorded: kept outside Git
FIGS = DATA / "13주차_실험/영상확인"  # pictures and videos that show video frames: kept outside Git
EDGE_MARGIN_PX = 10  # demo.py: an outline this close to the frame edge is treated as cut by it


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


track = module_from_file("track_apples", HERE / "track_apples.py")
color = module_from_file("color_features", WEEK.parent / "2026-11-16/익음도보강/color_features.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--end", type=float)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    stop = round(args.end * fps) if args.end is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sw, sh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    w, h = [2 * round(640 * v / max(sw, sh)) for v in (sw, sh)]
    tracks, next_id, frames = {}, 1, 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for n in range(stop):
            ok, full = cap.read()
            if not ok:
                break
            frame = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
            p = model.predict(frame, imgsz=args.imgsz, conf=0.25, retina_masks=True, device=0, verbose=False)[0]
            boxes = p.boxes.xyxy.cpu().numpy()
            ids, next_id = track.associate(tracks, boxes, n, next_id)
            frames += 1
            if p.masks is None:
                continue
            masks = p.masks.data.cpu().numpy() > 0.5
            assert masks.shape[1:] == (h, w), masks.shape
            rgb = frame[:, :, ::-1]
            for j, k in enumerate(ids):
                m = masks[j]
                if m.sum() < 5:
                    continue
                contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                ys, xs = np.nonzero(m)
                edge = bool(xs.min() <= EDGE_MARGIN_PX or ys.min() <= EDGE_MARGIN_PX
                            or xs.max() >= w - 1 - EDGE_MARGIN_PX or ys.max() >= h - 1 - EDGE_MARGIN_PX)
                f.write(json.dumps(dict(
                    frame=n, track=int(k), conf=round(float(p.boxes.conf[j]), 4),
                    box=[round(float(v), 1) for v in boxes[j]], area=int(m.sum()), edge=edge,
                    features=[round(float(v), 6) for v in color.features(rgb[m])],
                    contours=[c.reshape(-1, 2).tolist() for c in contours if len(c) >= 3])) + "\n")
    cap.release()
    args.out.with_suffix(".meta.json").write_text(json.dumps(dict(
        video=args.video.name, weights=args.weights.name, fps=fps, frames=frames, width=w, height=h,
        imgsz=args.imgsz, conf=0.25, retina_masks=True, colour_feature_version=color.VERSION), ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(args.video.name, frames, "frames", w, h)


if __name__ == "__main__":
    main()
