"""Turn the picked candidates of each segment into tracked masks for every frame with SAM 2.1 video (YOLO venv).

picks.json (next to this script) lists, per segment, which candidate numbers on frame 0 are apples ("apples"),
which are blurred blobs that may be apples but cannot be outlined ("ignore": neither a miss nor a false outline when
scoring; background when training), and extra apple boxes [x1, y1, x2, y2] for apples no candidate covered
("add_boxes"; SAM 2 image mode turns each into a mask). The picks were made by eye on candidates/<segment>.jpg.

All picked objects are prompted on frame 0 as masks and propagated through the segment by SAM2VideoPredictor, so
each apple keeps its number over time. Objects that appear only after frame 0 are not labelled, which is why the
segments are 2-3 s; check/<segment>_*.jpg shows the first, middle and last frame for a visual check.
Output: labels/<segment>.jsonl, one line per frame: {"frame", "apples": [{"id", "box", "area", "contours"}], "ignore": [...]}.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import segments as seg

PICKS = json.loads((seg.HERE / "picks.json").read_text(encoding="utf-8"))
SAM_W = seg.WEEK / "weights/sam2.1_b.pt"
CHUNK = 12


def hq_video(name, meta):
    out = seg.WORK / "segments" / f"{name}_hq.mp4"
    if not out.exists():
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(meta["fps"]),
                        "-i", str(seg.WORK / "frames" / name / "%04d.png"), "-c:v", "libx264", "-crf", "12",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def box_masks(frame, boxes):
    if not boxes:
        return []
    from ultralytics import SAM
    r = SAM(str(SAM_W)).predict(frame, bboxes=boxes, device=0, verbose=False)[0]
    return list(r.masks.data.cpu().numpy() > 0.5)


def polygons(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in cs if len(c) >= 3]


def run(name):
    from ultralytics.models.sam import SAM2VideoPredictor
    meta = json.loads((seg.WORK / "segments" / f"{name}.json").read_text(encoding="utf-8"))
    pick = PICKS[name]
    cand = np.load(seg.WORK / "candidates" / f"{name}.npz")["masks"]
    frame0 = seg.imread(seg.WORK / "frames" / name / "0000.png")
    # every picked apple is re-segmented by SAM 2 from its box: detector masks are cut straight at the box edge and
    # coarse (1/4-input grid), SAM's are not; added boxes go through the same call
    boxes = []
    for i in pick["apples"]:
        ys, xs = np.nonzero(cand[i])
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    apples = box_masks(frame0, boxes + pick.get("add_boxes", []))
    ignore = [cand[i] for i in pick.get("ignore", [])]
    objs = apples + ignore
    n_apples = len(apples)
    rows = [dict(frame=k, apples=[], ignore=[]) for k in range(meta["frames"])]
    # objects are tracked CHUNK at a time: 39 objects at once filled the 8 GB GPU and stalled; ids stay global
    for start in range(0, len(objs), CHUNK):
        part = objs[start:start + CHUNK]
        pred = SAM2VideoPredictor(overrides=dict(model=str(SAM_W), imgsz=1024, conf=0.0, save=False, verbose=False, device=0))
        for k, r in enumerate(pred(source=str(hq_video(name, meta)), masks=np.stack(part).astype(np.float32), stream=True)):
            if r.masks is None or k >= len(rows):
                continue
            for m, cls in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                if m.sum() < 20:
                    continue
                gid = start + int(cls)
                ys, xs = np.nonzero(m)
                item = dict(id=gid, box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                            area=int(m.sum()), contours=polygons(m))
                (rows[k]["apples"] if gid < n_apples else rows[k]["ignore"]).append(item)
        del pred
        import torch
        torch.cuda.empty_cache()
    out = seg.WORK / "labels" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    check(name, rows, n_apples)
    per = [len(r["apples"]) for r in rows]
    print(name, meta["role"], "frames", len(rows), "apples picked", n_apples, "ignore", len(ignore),
          "apples per frame min/max", min(per), max(per), flush=True)


def check(name, rows, n_apples):
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 16)
    picks = [0, len(rows) // 2, len(rows) - 1]
    tiles = []
    for k in picks:
        im = Image.open(seg.WORK / "frames" / name / f"{k:04d}.png").convert("RGB")
        d = ImageDraw.Draw(im)
        for kind, col in (("apples", (255, 40, 40)), ("ignore", (120, 120, 255))):
            for a in rows[k][kind]:
                for c in a["contours"]:
                    pts = [tuple(p) for p in c]
                    d.line(pts + [pts[0]], fill=col, width=3)
                if kind == "apples":
                    d.text((a["box"][0] + 3, a["box"][1] + 2), str(a["id"]), font=font, fill=(255, 255, 0))
        d.rectangle([0, 0, 170, 24], fill=(0, 0, 0)); d.text((5, 2), f"{name} #{k}", font=font, fill=(255, 255, 255))
        tiles.append(im)
    W = sum(t.width for t in tiles) + 20
    c = Image.new("RGB", (W, tiles[0].height), (255, 255, 255)); x = 0
    for t in tiles:
        c.paste(t, (x, 0)); x += t.width + 10
    out = seg.WORK / "check" / f"{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    c.thumbnail((2600, 2600)); c.save(out, quality=88)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(PICKS):
        run(name)
