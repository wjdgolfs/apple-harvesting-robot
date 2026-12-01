"""Inline labels v2: ripeness · diameter · weight right next to each apple, with tidier outlines (analysis venv).

Same values and label placement as inline_labels.py (사과별_지름_예상무게.csv, unchanged), three display fixes:
- outline: GrabCut (refine) could dip into the dark gap beside the stalk, and a leaf lying across an apple made the
  visible outline loop around the leaf. The apple's outer boundary (convex hull, rounded) is drawn when it adds at
  most 60% to the visible area; a more heavily hidden apple keeps its visible shape (closing only);
- the leader from label to apple is drawn thicker with a dot on the apple edge, so crowded scenes stay readable;
- RGB-D photos are cropped to the photo (the dataset pads with black) and fill the frame.
Numbers are not recomputed: the CSV values come from size_video.py.
Output: 사과옆_익음도_지름_무게_v2.mp4 and 사과옆_라벨_v2_*.jpg
"""
import csv
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw

from orchard_demo import OUT, TEAM, TEST, WORK, load, prepare, records
from refine_foreground import image_at, refine
from render_demo import PALETTE, encoder
from size_video import ROOT, decode_rle
from inline_labels import FOOT, HEIGHT, INK, NOTE, TAG, WHITE, WIDTH, label_width, placement

HULL_GAIN = 1.6  # 1.15 left loops where a leaf crosses the apple (the visible mask wraps around the leaf)
# --no-size (12/1): video without depth shows ripeness only. The RGB diameter is a Fuji appearance guess, not a
# measurement, so the final video demo leaves diameter and weight to the RGB-D photos (2026-12-01/RGBD시연).
SHOW_SIZE = True


def chaikin(pts, rounds=3):
    """Corner cutting: rounds the straight hull segments and the 1/4-grid steps of the detector masks."""
    p = pts.astype(np.float32)
    for _ in range(rounds):
        q = np.roll(p, -1, axis=0)
        p = np.stack([.75 * p + .25 * q, .25 * p + .75 * q], axis=1).reshape(-1, 2)
    return np.rint(p).astype(np.int32)


def raster(contours, shape):
    m = np.zeros(shape, np.uint8)
    for c in contours:
        cv2.fillPoly(m, [np.asarray(c, np.int32).reshape(-1, 1, 2)], 1)
    return m


def tidy(contours, shape, others=None):
    """One clean, rounded outline per apple: fill dents (stalk gap, a leaf across the apple), keep large occlusions,
    and never grow into a neighbouring apple: pixels of the other apples in the frame (`others`) are removed from
    the filled shape, so an apple hidden behind another stops at that apple's edge instead of crossing it."""
    own = raster(contours, shape)
    if own.sum() == 0:
        return contours
    x, y, bw, bh = cv2.boundingRect(own)
    r = int(np.clip(round(min(bw, bh) * .04), 2, 9))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(own, cv2.MORPH_CLOSE, k)
    parts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    main = max(parts, key=cv2.contourArea)
    area = cv2.contourArea(main)
    hull = cv2.convexHull(main)
    filled = raster([hull], shape) if area > 0 and cv2.contourArea(hull) <= HULL_GAIN * area else raster([main], shape)
    if others is not None and others.any():
        filled = (filled & (1 - others)) | own
        filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k)
    parts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not parts:
        return contours
    out = cv2.approxPolyDP(max(parts, key=cv2.contourArea), 1.0, True)
    # one outline per apple: smaller pieces of the same mask are not drawn
    return [chaikin(out.reshape(-1, 2))]


def tidy_all(outlines, shape):
    """tidy every apple of one frame against the visible pixels of all the other apples."""
    vis = [raster(cs, shape) for cs in outlines]
    total = np.sum(vis, axis=0) if vis else None
    return [tidy(cs, shape, ((total - v) > 0).astype(np.uint8)) for cs, v in zip(outlines, vis)]


def draw(rgb, items, previous, footer, credit):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for row, cs in items:
        for c in cs:
            cv2.fillPoly(mask, [c], 1)
        cv2.polylines(rgb, cs, True, INK, 4, cv2.LINE_AA)
        cv2.polylines(rgb, cs, True, PALETTE[row["ripeness"]], 2, cv2.LINE_AA)
    integral = cv2.integral(mask)
    boxes, tags, offsets = [], [], {}
    for row, cs in sorted(items, key=lambda item: int(item[0]["id"])):
        if SHOW_SIZE:
            text = f"{row['ripeness']} · {float(row['diameter_mm']):.0f} mm · {float(row['weight_g']):.0f} g"
            if row["extrapolated"] == "True":
                text += "*"
        else:
            text = row["ripeness"]
        w, h = label_width(text), 25
        points = np.concatenate(cs).reshape(-1, 2)
        x, y, bw, bh = cv2.boundingRect(points)
        l, t = placement((x, y, bw, bh), w, h, boxes, integral, previous.get(row["id"]))
        boxes.append((l, t, l + w, t + h))
        offsets[row["id"]] = (l - x - bw / 2, t - y - bh / 2)
        edge = np.clip(points, (l, t), (l + w, t + h))
        i = np.square(points - edge).sum(axis=1).argmin()
        col = PALETTE[row["ripeness"]]
        a, b = tuple(int(v) for v in points[i]), tuple(int(v) for v in edge[i])
        if np.hypot(a[0] - b[0], a[1] - b[1]) > 3:
            cv2.line(rgb, a, b, INK, 4, cv2.LINE_AA)
            cv2.line(rgb, a, b, col, 2, cv2.LINE_AA)
        cv2.circle(rgb, a, 4, INK, -1, cv2.LINE_AA)
        cv2.circle(rgb, a, 3, col, -1, cv2.LINE_AA)
        tags.append((text, l, t, w, h, col))
    canvas = Image.new("RGB", (WIDTH, HEIGHT + FOOT), INK)
    canvas.paste(Image.fromarray(rgb), (0, 0))
    d = ImageDraw.Draw(canvas)
    for text, l, t, w, h, col in tags:
        d.rounded_rectangle((l, t, l + w, t + h), radius=5, fill=INK, outline=col, width=1)
        d.rounded_rectangle((l + 3, t + 4, l + 5, t + h - 4), radius=1, fill=col)
        d.text((l + 10, t + h / 2), text, font=TAG, fill=WHITE, anchor="lm")
    d.text((15, HEIGHT + FOOT / 2), footer, font=NOTE, fill=WHITE, anchor="lm")
    d.text((WIDTH - 15, HEIGHT + FOOT / 2), credit, font=NOTE, fill=(197, 212, 204), anchor="rm")
    return canvas, offsets


def photo_crop(arr):
    """Bounding box of the photo inside the dataset's black padding."""
    ys, xs = np.nonzero(arr.max(axis=2) > 8)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def merged_records(name, _model):
    """Detections of detect_more.py (v4 small + v4 nano, re-tracked)."""
    import json
    frames = defaultdict(list)
    for line in (OUT / "cache" / f"merged_{name}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line); frames[r["frame"]].append(r)
    return frames


def main(csv_name="사과별_지름_예상무게.csv", merged=False, video="사과옆_익음도_지름_무게_v2.mp4", tag="v2", sam=False,
         scenes=TEST, photos=("_MG_2669_18", "_MG_2756_08"), sam_files=("sam_outlines.json",), rgb_footer=None):
    """sam=True: outlines from sam_outlines.py (traced on enlarged crops, leaves left out, already corrected) are
    drawn as they are, without the convex fill; apples SAM could not trace keep the previous outline + tidy."""
    import json
    sam_lines = {}
    for f in (sam_files if sam else ()):
        sam_lines.update(json.loads((OUT / "cache" / f).read_text(encoding="utf-8")))
    load_records = merged_records if merged else records
    values = defaultdict(list)
    with (OUT / csv_name).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            values[row["source"], int(row["frame"])].append(row)
    drawn = 0
    rgb_footer = rgb_footer or "익음도 · 지름 · 예상 무게   |   모두 후지 사진으로 학습한 추정, 지름은 깊이 없이 색·모양으로   |   * 무게식 범위 밖"
    with encoder(video, WIDTH, HEIGHT + FOOT) as stream:
        for name in scenes:
            frames = prepare(load_records(name, "v4s"))
            meta = load(WORK / "segments" / f"{name}.json")
            n, fps = meta["frames"], meta["fps"]
            repeats = np.bincount(np.minimum(n - 1, np.floor(np.arange(round(n * 30 / fps)) * fps / 30 + 1e-7).astype(int)), minlength=n)
            previous = {}
            for k in range(n):
                bgr = image_at(name, k)
                tracks = {p["track"]: p for p in frames[k]}
                rows_k = values[name, k]
                keys = [f"{name}/{k}/{int(row['id'])}" for row in rows_k]
                outlines = tidy_all([refine(bgr, tracks[int(row["id"])]["smooth"]) for row in rows_k], bgr.shape[:2])
                outlines = [[np.asarray(c, np.int32) for c in sam_lines[key]] if key in sam_lines else o
                            for key, o in zip(keys, outlines)]
                items = list(zip(rows_k, outlines))
                canvas, previous = draw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), items, previous, rgb_footer, "팀원 촬영 영상" if name.startswith("friend") else f"Pixabay {name.split('_')[0]}")
                drawn += len(items)
                if k == n // 2:
                    canvas.save(OUT / f"사과옆_라벨_{tag}_{name.split('_')[0]}.jpg", quality=93)
                stream.write(canvas.tobytes() * int(repeats[k]))
        folder = TEAM / "검출재학습"
        for stem in photos:
            res = load(folder / "데모_v4s" / f"{stem}_결과.json")
            path = next(p for s in ("test", "val", "train") if (p := ROOT / "ripeness" / s / "images" / res["image"]).exists())
            with Image.open(path) as im:
                full = np.array(im.convert("RGB"))
            H0, W0 = full.shape[:2]
            x0, y0, x1, y1 = photo_crop(full)
            crop = full[y0:y1, x0:x1]
            scale = min(WIDTH / crop.shape[1], HEIGHT / crop.shape[0])
            tw, th = round(crop.shape[1] * scale), round(crop.shape[0] * scale)
            ox, oy = (WIDTH - tw) // 2, (HEIGHT - th) // 2
            rgb = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
            rgb[oy:oy + th, ox:ox + tw] = np.array(Image.fromarray(crop).resize((tw, th), Image.Resampling.LANCZOS))
            raw = load(folder / "지름/검출마스크_5장_v4s/raw" / f"{stem}.json")
            masks = {str(r["id"]): r["segmentation"] for r in raw["instances"]}
            lookup = {str(r["number"]): str(r["id"]) for r in res["apples"]}
            raw_outlines = []
            for row in values[stem, 0]:
                m = decode_rle(masks[lookup[row["id"]]], (H0, W0)).astype(np.uint8)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                raw_outlines.append([np.rint((c.reshape(-1, 2) - [x0, y0]) * scale + [ox, oy]).astype(np.int32) for c in cs])
            outlines = tidy_all(raw_outlines, (HEIGHT, WIDTH))
            for j, row in enumerate(values[stem, 0]):
                key = f"{stem}/{lookup[row['id']]}"
                if key in sam_lines:
                    outlines[j] = [np.rint((np.asarray(c, float) - [x0, y0]) * scale + [ox, oy]).astype(np.int32) for c in sam_lines[key]]
            items = list(zip(values[stem, 0], outlines))
            canvas, _ = draw(rgb, items, {}, "익음도 · 지름 · 예상 무게   |   RGB-D: 깊이로 잰 지름   |   * 무게식 범위 밖",
                             "AmodalAppleSize_RGB-D · Gené-Mola 외 · CC BY 4.0")
            canvas.save(OUT / f"사과옆_라벨_{tag}_{stem}.jpg", quality=93)
            drawn += len(items)
            payload = canvas.tobytes()
            for _ in range(90):
                stream.write(payload)
    assert drawn == sum(map(len, values.values()))
    print(f"Rendered {drawn} source observations.")


if __name__ == "__main__":
    import sys
    if "--videos" in sys.argv and "--no-size" in sys.argv:
        # python inline_labels_v2.py --videos --no-size -> 사과옆_익음도_영상.mp4, 사과옆_라벨_익음도_*.jpg
        SHOW_SIZE = False
        main("사과별_지름_예상무게_영상.csv", True, "사과옆_익음도_영상.mp4", "익음도", sam=True,
             scenes=TEST + ("friend_t1",), photos=(), sam_files=tuple(f"sam_outlines_{n}.json" for n in TEST + ("friend_t1",)),
             rgb_footer="익음도   |   후지 사진으로 학습한 색 기준   |   영상에는 깊이가 없어 지름·무게는 RGB-D 사진에서만 표시")
    elif "--videos" in sys.argv:
        main("사과별_지름_예상무게_영상.csv", True, "사과옆_익음도_지름_무게_영상.mp4", "영상", sam=True,
             scenes=TEST + ("friend_t1",), photos=(), sam_files=tuple(f"sam_outlines_{n}.json" for n in TEST + ("friend_t1",)))
    elif "--sam" in sys.argv:
        main("사과별_지름_예상무게_v3.csv", True, "사과옆_익음도_지름_무게_v4.mp4", "v4", sam=True)
    elif "--merged" in sys.argv:
        main("사과별_지름_예상무게_v2.csv", True, "사과옆_익음도_지름_무게_v3.mp4", "v3")
    else:
        main()
