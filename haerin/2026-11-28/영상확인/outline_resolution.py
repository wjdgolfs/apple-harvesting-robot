"""Same frame, same model (v3), YOLO venv: outline at input 640 with the default mask, input 640 with full-resolution
masks (detection box drawn), and input 1280. Shows why the outlines in the tracking videos look angular."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
D = DATA / "13주차_실험/움직이는사과"  # internet clips, source and licence not recorded: kept outside Git
FIGS = DATA / "13주차_실험/영상확인"  # pictures and videos that show video frames: kept outside Git
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGS / "윤곽_마스크해상도.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
model = YOLO(str(WEEK / "weights/minneapple_epoch08_joint_ft_v3.pt"))
# clip, frame, crop boxes (x0, y0, x1, y1) in tracker-frame pixels
CASES = [("나뭇가지_사과.mp4", 169, [(1040, 420, 1200, 570), (690, 140, 830, 270)]),
         ("붉은사과_과수원.mp4", 120, [(248, 1026, 408, 1186)])]


def frame_of(name, i):
    cap = cv2.VideoCapture(str(D / name)); sw, sh = cap.get(3), cap.get(4)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); cap.release()
    w, h = [2 * round(640 * v / max(sw, sh)) for v in (sw, sh)]
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)


S = 4
tiles = []
for name, i, crops in CASES:
    frame = frame_of(name, i)
    low = model.predict(frame, imgsz=640, conf=0.25, verbose=False, device=0)[0]
    high = model.predict(frame, imgsz=640, conf=0.25, retina_masks=True, verbose=False, device=0)[0]
    big = model.predict(frame, imgsz=1280, conf=0.25, retina_masks=True, verbose=False, device=0)[0]
    proto = low.masks.data.shape[1:]
    for box in crops:
        x0, y0, x1, y1 = box
        base = Image.fromarray(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)
        a, b, e = base.copy(), base.copy(), base.copy()
        da, db, de = ImageDraw.Draw(a), ImageDraw.Draw(b), ImageDraw.Draw(e)
        for (x1b, y1b, x2b, y2b) in high.boxes.xyxy.cpu().numpy():
            db.rectangle([(x1b - x0) * S, (y1b - y0) * S, (x2b - x0) * S, (y2b - y0) * S], outline=(0, 220, 255), width=2)
        for m in big.masks.data.cpu().numpy() > 0.5:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                pts = [((x - x0 + 0.5) * S, (y - y0 + 0.5) * S) for x, y in c.reshape(-1, 2)]
                if len(pts) > 2:
                    de.line(pts + [pts[0]], fill=(255, 221, 0), width=4)
        for poly in low.masks.xy:  # what track_apples.py draws
            pts = [((x - x0) * S, (y - y0) * S) for x, y in poly]
            if len(pts) > 2:
                da.line(pts + [pts[0]], fill=(255, 221, 0), width=4)
        for m in high.masks.data.cpu().numpy() > 0.5:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                pts = [((x - x0 + 0.5) * S, (y - y0 + 0.5) * S) for x, y in c.reshape(-1, 2)]
                if len(pts) > 2:
                    db.line(pts + [pts[0]], fill=(255, 221, 0), width=4)
        tiles.append((name, i, a, b, e, proto, frame.shape))
    print(name, "frame", frame.shape[1::-1], "default mask grid", tuple(proto), "retina", tuple(high.masks.data.shape[1:]))

font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 24)
small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)
tw = max(t[2].width for t in tiles); th = max(t[2].height for t in tiles)
gap, top = 20, 100
W = gap + 3 * (tw + gap); H = top + len(tiles) * (th + 40) + 50
c = Image.new("RGB", (W, H), (250, 249, 245)); d = ImageDraw.Draw(c)
d.text((gap, 16), "같은 프레임, 같은 v3 모델: 입력 크기와 마스크 해상도에 따른 윤곽 (×4 확대)", font=font, fill=(20, 20, 20))
d.text((gap, 56), "① 입력 640, 영상 추적 기본값   ② 입력 640, 원본 해상도 마스크 (하늘색 = 검출 상자)   ③ 입력 1280, 원본 해상도 마스크", font=small, fill=(60, 60, 60))
y = top
for name, i, a, b, e, proto, shape in tiles:
    c.paste(a, (gap, y)); c.paste(b, (gap + tw + gap, y)); c.paste(e, (gap + 2 * (tw + gap), y))
    note = f"{name[:-4]} {i}번째 프레임 · 기본 마스크 격자 {proto[1]}×{proto[0]} → 화면 {shape[1]}×{shape[0]}"
    d.text((gap, y + th + 6), note, font=small, fill=(70, 70, 70))
    y += th + 40
d.text((gap, H - 34), "인터넷 과수원 영상(출처·라이선스 기록 없음, 공유 금지)", font=small, fill=(120, 120, 120))
c.save(OUT); print("saved", c.size)
