"""Prepare the team-mate's own clip like the test segments (YOLO venv): frames, v4 small / nano tracks, COCO refs.

Input: Downloads/KakaoTalk_20261130_204528479.mp4 (1280x720, 24 fps, 13.6 s), filmed by a team-mate.
Output (same layout as 검출재학습/segments.py and confirm_apples.py, scene name friend_t1, no ground truth):
  검출재학습/segments/friend_t1.json, friend_t1_hq.mp4, 검출재학습/frames/friend_t1/*.png,
  검출재학습/preds/{v4s,v4n}/friend_t1.jsonl (영상확인/track_ripeness.py, input 640), cache/coco_friend_t1.json
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "검출재학습"
TEAM = Path("C:/apple-harvest-vision/haerin/2026-11-28")
SRC = Path.home() / "Downloads/KakaoTalk_20261130_204528479.mp4"
NAME = "friend_t1"
COCO = Path("C:/apple-harvest-vision/haerin/2026-11-16/통합데모/weights/yolov8x-seg.pt")


def main():
    cap = cv2.VideoCapture(str(SRC))
    fps = cap.get(cv2.CAP_PROP_FPS)
    sw, sh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    w, h = [2 * round(640 * v / max(sw, sh)) for v in (sw, sh)]
    fdir = WORK / "frames" / NAME
    fdir.mkdir(parents=True, exist_ok=True)
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if (f.shape[1], f.shape[0]) != (w, h):
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", f)
        (fdir / f"{n:04d}.png").write_bytes(buf.tobytes())
        n += 1
    cap.release()
    meta = dict(name=NAME, clip=SRC.name, role="demo", start_s=0.0, first_frame=0, frames=n, fps=fps, width=w, height=h,
                source_size=[int(sw), int(sh)], note="team-mate's own footage, no ground truth")
    (WORK / "segments" / f"{NAME}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hq = WORK / "segments" / f"{NAME}_hq.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(fdir / "%04d.png"),
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(hq)], check=True)
    print("frames", n, w, h, fps, flush=True)
    for model, weights in (("v4s", "close_v4s.pt"), ("v4n", "close_v4n.pt")):
        out = WORK / "preds" / model / f"{NAME}.jsonl"
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(TEAM / "영상확인/track_ripeness.py"), str(hq),
                        str(TEAM / "weights" / weights), str(out), "--imgsz", "640"], check=True, cwd=str(TEAM / "영상확인"))
        print(model, "done", flush=True)
    from ultralytics import YOLO
    yolo = YOLO(str(COCO))
    apple = next(i for i, nm in yolo.names.items() if nm == "apple")
    boxes = []
    for k in range(n):
        bgr = cv2.imdecode(np.fromfile(str(fdir / f"{k:04d}.png"), np.uint8), cv2.IMREAD_COLOR)
        r = yolo.predict(bgr, imgsz=640, conf=.25, classes=[apple], device=0, verbose=False)[0]
        boxes.append(r.boxes.xyxy.cpu().tolist())
    (HERE / "cache" / f"coco_{NAME}.json").write_text(json.dumps(boxes), encoding="utf-8")
    print("coco refs", n, flush=True)


if __name__ == "__main__":
    main()
