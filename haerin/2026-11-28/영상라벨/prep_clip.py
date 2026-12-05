"""Prepare any close-up clip segment like the test segments (YOLO venv), generalising friend_clip.py (12/5).

  python prep_clip.py SRC NAME --start S --seconds T [--step K] [--crop X Y W H]
SRC: a video in 13주차_실험/근접영상. The segment starts at S seconds and lasts T seconds; --step K keeps every
K-th frame (60 fps -> 30 fps); --crop cuts a 16:9 window (source pixels) out of a vertical video. Frames are
scaled to 1280 x 720. Writes, like friend_clip.py: 검출재학습/segments/NAME.json and NAME_hq.mp4,
검출재학습/frames/NAME/*.png, 검출재학습/preds/{v4s,v4n}/NAME.jsonl (영상확인/track_ripeness.py, input 640),
cache/coco_NAME.json. No ground truth.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "검출재학습"
TEAM = Path("C:/apple-harvest-vision/haerin/2026-11-28")
COCO = Path("C:/apple-harvest-vision/haerin/2026-11-16/통합데모/weights/yolov8x-seg.pt")
W, H = 1280, 720


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("name")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    args = ap.parse_args()
    for p in (WORK / "segments" / f"{args.name}.json", WORK / "frames" / args.name):
        if p.exists():
            raise SystemExit(f"{p} already exists; choose another name")
    cap = cv2.VideoCapture(str(args.src))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    sw, sh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    first = round(args.start * fps_src)
    total = round(args.seconds * fps_src)
    fps = fps_src / args.step
    fdir = WORK / "frames" / args.name
    fdir.mkdir(parents=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    n = 0
    for k in range(total):
        ok, f = cap.read()
        if not ok:
            break
        if k % args.step:
            continue
        if args.crop:
            x, y, w, h = args.crop
            f = f[y:y + h, x:x + w]
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", f)
        (fdir / f"{n:04d}.png").write_bytes(buf.tobytes())
        n += 1
    cap.release()
    meta = dict(name=args.name, clip=args.src.stem, role="demo", start_s=args.start, first_frame=first, frames=n,
                fps=fps, width=W, height=H, source_size=[int(sw), int(sh)], step=args.step, crop=args.crop,
                note="ripe-apple demo segment; not used in training; no ground truth")
    (WORK / "segments" / f"{args.name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hq = WORK / "segments" / f"{args.name}_hq.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(fps), "-i",
                    str(fdir / "%04d.png"), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(hq)], check=True)
    print("frames", n, W, H, round(fps, 3), flush=True)
    for model, weights in (("v4s", "close_v4s.pt"), ("v4n", "close_v4n.pt")):
        out = WORK / "preds" / model / f"{args.name}.jsonl"
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(TEAM / "영상확인/track_ripeness.py"), str(hq),
                        str(TEAM / "weights" / weights), str(out), "--imgsz", "640"], check=True, cwd=str(TEAM / "영상확인"))
    from ultralytics import YOLO
    yolo = YOLO(str(COCO))
    apple = next(i for i, nm in yolo.names.items() if nm == "apple")
    boxes = []
    for k in range(n):
        bgr = cv2.imdecode(np.fromfile(str(fdir / f"{k:04d}.png"), np.uint8), cv2.IMREAD_COLOR)
        r = yolo.predict(bgr, imgsz=640, conf=.25, classes=[apple], device=0, verbose=False)[0]
        boxes.append(r.boxes.xyxy.cpu().tolist())
    (HERE / "cache" / f"coco_{args.name}.json").write_text(json.dumps(boxes), encoding="utf-8")
    print(args.name, "ready", flush=True)


if __name__ == "__main__":
    main()
