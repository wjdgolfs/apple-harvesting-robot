"""Cut the Pixabay close-range clips into short segments and draw numbered candidate outlines on each segment's
first frame (YOLO venv).

Only Pixabay clips are used for labels and training: the Pexels terms forbid automated collection for machine-learning
purposes, the Pixabay Content License has no such limit. Clips are split by clip, never by frame: TEST clips give one
continuous 3 s segment each with tracked ground truth (labels.py), TRAIN/VAL clips give 2 s segments that are sampled
for training. Frames are resized so the long side is 1280, as in 영상확인/track_apples.py, so ground truth, tracking
and training all use the same pixels.

Candidates on frame 0 = SAM 2.1 "segment everything" masks that look like a fruit (solid, not huge) + v3 and
Multi-Stage-only detections at confidence 0.1, de-duplicated by mask IoU. A person (here: Claude, by eye) then picks
the apple numbers in picks.json; candidates are only a menu, so an apple missed by every detector can still be picked
from the SAM masks or added as a box.

Usage: python segments.py            (all segments)    python segments.py 91515_t1   (one segment)
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
DATA = Path(os.environ.get("APPLE_DATA_ROOT", "D:/Apple-harvest-data"))
CLIPS = DATA / "13주차_실험/근접영상"
WORK = DATA / "13주차_실험/검출재학습"  # segments, candidates, labels and datasets: outside Git (clip licence)
LONG_SIDE = 1280
# name: (clip, role, start s, length s)
SEGMENTS = {
    "91515_t1": ("pixabay_91515", "test", 14.0, 3.0),
    "126036_t1": ("pixabay_126036", "test", 26.0, 3.0),
    "47166_t1": ("pixabay_47166", "test", 10.5, 3.0),
    "90990_t1": ("pixabay_90990", "test", 9.0, 3.0),
    "292292_a": ("pixabay_292292", "train", 1.0, 2.0),
    "292292_b": ("pixabay_292292", "train", 6.0, 2.0),
    "28122_a": ("pixabay_28122", "train", 5.0, 2.0),
    "28122_b": ("pixabay_28122", "train", 18.0, 2.0),
    "28122_c": ("pixabay_28122", "val", 30.0, 2.0),
    "176489_a": ("pixabay_176489", "train", 2.0, 2.0),
    "176489_b": ("pixabay_176489", "train", 8.0, 2.0),
    "364776_a": ("pixabay_364776", "train", 2.0, 2.0),
    "364776_b": ("pixabay_364776", "train", 9.0, 2.0),
    "128720_a": ("pixabay_128720", "train", 2.0, 2.0),
    "128720_b": ("pixabay_128720", "val", 7.0, 2.0),
}
DETECTORS = {"v3": WEEK / "weights/minneapple_epoch08_joint_ft_v3.pt", "ms": WEEK / "weights/multistage_only_best.pt"}


def cut(name):
    clip, role, start, length = SEGMENTS[name]
    out = WORK / "segments" / f"{name}.mp4"
    cap = cv2.VideoCapture(str(CLIPS / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    sw, sh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    w, h = [2 * round(LONG_SIDE / 2 * v / max(sw, sh)) for v in (sw, sh)]
    first, n = round(start * fps), round(length * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA))
    cap.release()
    # frames are kept as PNG (cv2.imwrite fails silently on non-ASCII paths, so encode and write the bytes);
    # labels.py and the detectors read these PNGs or an x264 video made from them
    fdir = WORK / "frames" / name
    fdir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        ok, buf = cv2.imencode(".png", f)
        assert ok
        (fdir / f"{i:04d}.png").write_bytes(buf.tobytes())
    meta = dict(name=name, clip=clip, role=role, start_s=start, first_frame=first, frames=len(frames), fps=fps,
                width=w, height=h, source_size=[int(sw), int(sh)])
    (WORK / "segments" / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta, frames


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    return inter / max(np.logical_or(a, b).sum(), 1)


def fruit_like(m, frame_area):
    area = m.sum()
    if not (frame_area * 0.0004 <= area <= frame_area * 0.3):
        return False
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return False
    c = max(cs, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    x, y, bw, bh = cv2.boundingRect(c)
    return hull > 0 and cv2.contourArea(c) / hull >= 0.88 and max(bw, bh) / max(min(bw, bh), 1) <= 2.2


def candidates(name, frame):
    from ultralytics import SAM, YOLO
    h, w = frame.shape[:2]
    cands = []
    for key, weights in DETECTORS.items():
        p = YOLO(str(weights)).predict(frame, imgsz=640, conf=0.1, retina_masks=True, device=0, verbose=False)[0]
        if p.masks is not None:
            for m, c in zip(p.masks.data.cpu().numpy() > 0.5, p.boxes.conf.cpu().numpy()):
                cands.append(dict(src=f"{key} {c:.2f}", mask=m))
    sam = SAM(str(WEEK / "weights/sam2.1_b.pt"))
    r = sam.predict(frame, device=0, verbose=False)[0]
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy() > 0.5:
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if fruit_like(m, h * w):
                cands.append(dict(src="sam", mask=m))
    kept = []
    for c in sorted(cands, key=lambda c: c["src"] == "sam"):  # detector masks first, SAM fills the gaps
        if all(mask_iou(c["mask"], k["mask"]) < 0.6 for k in kept):
            kept.append(c)
    return kept


def draw(name, frame, kept):
    im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    over = im.copy()
    d = ImageDraw.Draw(over)
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 15)
    colours = [(255, 64, 64), (64, 160, 255), (255, 210, 0), (190, 90, 255), (0, 220, 120), (255, 128, 0)]
    for i, c in enumerate(kept):
        col = colours[i % len(colours)]
        cs, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cc in cs:
            pts = [tuple(p[0]) for p in cc]
            if len(pts) >= 3:
                d.line(pts + [pts[0]], fill=col, width=2)
        ys, xs = np.nonzero(c["mask"])
        cx, cy = int(xs.mean()), int(ys.mean())
        d.rectangle([cx - 13, cy - 10, cx + 13, cy + 10], fill=(0, 0, 0))
        d.text((cx - 10, cy - 9), str(i), font=font, fill=col)
    out = WORK / "candidates" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    side = Image.new("RGB", (im.width * 2 + 10, im.height), (255, 255, 255))
    side.paste(im, (0, 0)); side.paste(over, (im.width + 10, 0))
    side.save(out, quality=90)
    np.savez_compressed(WORK / "candidates" / f"{name}.npz", masks=np.stack([c["mask"] for c in kept]) if kept else np.zeros((0, *frame.shape[:2]), bool),
                        src=np.array([c["src"] for c in kept]))
    return out


def imread(path):
    """cv2.imread does not open non-ASCII paths on Windows."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def main():
    args = sys.argv[1:]
    frames_only = "--frames-only" in args  # re-cut frames without recomputing candidates (keeps the picked numbers)
    names = [a for a in args if not a.startswith("--")] or list(SEGMENTS)
    for name in names:
        meta, frames = cut(name)
        if frames_only:
            print(name, "frames", len(frames), flush=True)
            continue
        kept = candidates(name, frames[0])
        out = draw(name, frames[0], kept)
        print(name, meta["role"], meta["frames"], "frames", meta["width"], meta["height"], "candidates", len(kept), "->", out.name, flush=True)


if __name__ == "__main__":
    main()
