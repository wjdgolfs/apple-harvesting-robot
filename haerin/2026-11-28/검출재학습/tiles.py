"""Helper for picking by eye (YOLO venv): one tile per candidate (crop around it, outline drawn, number on top) and
the first frame cut into zoomed quarters with all candidate numbers, so small apples in dense scenes can be judged.

Usage: python tiles.py <segment> [<segment> ...]   -> candidates/<segment>_tiles.jpg, candidates/<segment>_q{1..4}.jpg
"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import segments as seg

FONT = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 16)


def outline(d, m, col, dx=0, dy=0, s=1.0):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        pts = [((p[0][0] - dx) * s, (p[0][1] - dy) * s) for p in c]
        if len(pts) >= 3:
            d.line(pts + [pts[0]], fill=col, width=2)


def main(name):
    frame = Image.open(seg.WORK / "frames" / name / "0000.png").convert("RGB")
    masks = np.load(seg.WORK / "candidates" / f"{name}.npz")["masks"]
    W, H = frame.size
    T, cols = 150, 10
    rows = (len(masks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (T + 4), max(rows, 1) * (T + 4)), (255, 255, 255))
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        r = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.8 + 12
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
        x1, y1 = int(min(W, cx + r)), int(min(H, cy + r))
        crop = frame.crop((x0, y0, x1, y1))
        s = T / max(crop.width, crop.height)
        crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))))
        d = ImageDraw.Draw(crop)
        outline(d, m, (255, 0, 255), x0, y0, s)
        tile = Image.new("RGB", (T, T), (30, 30, 30)); tile.paste(crop, (0, 0))
        dd = ImageDraw.Draw(tile); dd.rectangle([0, 0, 34, 20], fill=(0, 0, 0)); dd.text((3, 1), str(i), font=FONT, fill=(255, 255, 0))
        sheet.paste(tile, ((i % cols) * (T + 4), (i // cols) * (T + 4)))
    sheet.save(seg.WORK / "candidates" / f"{name}_tiles.jpg", quality=90)
    over = frame.copy(); d = ImageDraw.Draw(over)
    for i, m in enumerate(masks):
        outline(d, m, (255, 0, 255))
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        d.rectangle([cx - 11, cy - 9, cx + 11, cy + 9], fill=(0, 0, 0)); d.text((cx - 9, cy - 9), str(i), font=FONT, fill=(255, 255, 0))
    for q, (x0, y0) in enumerate([(0, 0), (W // 2, 0), (0, H // 2), (W // 2, H // 2)], 1):
        a = frame.crop((x0, y0, x0 + W // 2, y0 + H // 2)).resize((W, H))
        b = over.crop((x0, y0, x0 + W // 2, y0 + H // 2)).resize((W, H))
        c = Image.new("RGB", (W, H * 2 + 6), (255, 255, 255)); c.paste(a, (0, 0)); c.paste(b, (0, H + 6))
        c.save(seg.WORK / "candidates" / f"{name}_q{q}.jpg", quality=88)
    print(name, len(masks), "candidates")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
