"""Does video-style encoding push ripe Fuji apples towards '미숙'? (analysis venv, ffmpeg on PATH)

Why: in the team-mate's clip (13주차, KakaoTalk file, 1280 x 720) the colour model called 34 of 35 apples '미숙'
and 1 '보류'. One explanation is the video itself: phone encoding and messenger re-encoding lower colour saturation and
smear chroma (4:2:0), so fewer pixels pass the model's 'deep red' test (red hue, saturation >= 0.25).

Test: the evaluation photos of Fuji-Ripeness-Size (the same 3,023 uncovered regions as 2026-11-28/조명) are degraded
as a whole photo, the labelled region is then read exactly as before, and the unchanged colour model and thresholds
(ripe >= error_types.json strict threshold, unripe < 0.54, hold in between) score it. Nothing is fitted.

Conditions are approximations, listed in CONDITIONS. H.264 encodes each photo as a single intra frame (libx264,
yuv420p); real video also predicts frames from each other, which usually costs more detail at the same CRF, so the
H.264 rows are a mild version of what a phone does. Reported per condition: AP, holds, ripe calls and their
precision, where the ripe-labelled regions end up (익음/보류/미숙), transitions from the clean photo, and colour
medians (colour_stats.py). Up to six ripe regions with the largest score drop are saved as an example sheet.

    python evaluate_compression.py                  # all test regions
    python evaluate_compression.py --limit 40       # quick check on 40 photos
Output (--out, default this folder): 영상압축_결과.json, 영상압축_조건별.csv, 영상압축_영역별.csv, 영상압축_예시.png
"""

import argparse
import csv
import json
import os
import pickle
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from colour_stats import KEYS, medians, stats  # noqa: E402

CONDITIONS = {
    "원본": {},
    "채도 85%": dict(sat=0.85),
    "채도 70%": dict(sat=0.70),
    "해상도 1/2": dict(scale=0.5),
    "JPEG 품질 50": dict(jpeg=50),
    "H.264 CRF 23": dict(h264=(23,)),
    "H.264 CRF 30": dict(h264=(30,)),
    "H.264 CRF 36": dict(h264=(36,)),
    "폰 영상 근사 (1/2 + CRF 30)": dict(scale=0.5, h264=(30,)),
    "메신저 재전송 근사 (1/2 + CRF 30 두 번)": dict(scale=0.5, h264=(30, 30)),
}
FOCUS = "폰 영상 근사 (1/2 + CRF 30)"
SHEET = ("원본", "채도 70%", "H.264 CRF 30", FOCUS)
DECISIONS = ("익음", "보류", "미숙")
FONTS = ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def h264(rgb, crf, ffmpeg):
    """Encode one RGB frame with libx264 (yuv420p) and decode it again."""
    h, w = rgb.shape[:2]
    ph, pw = h + h % 2, w + w % 2  # 4:2:0 needs even sides
    frame = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge") if (ph, pw) != (h, w) else rgb
    quiet = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    encoded = subprocess.run(quiet + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{pw}x{ph}", "-i", "-",
                                      "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                                      "-f", "h264", "-"],
                             input=np.ascontiguousarray(frame).tobytes(), capture_output=True, check=True).stdout
    decoded = subprocess.run(quiet + ["-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             input=encoded, capture_output=True, check=True).stdout
    out = np.frombuffer(decoded, np.uint8)
    if out.size != ph * pw * 3:
        raise RuntimeError(f"ffmpeg returned {out.size} bytes for a {pw}x{ph} frame")
    return out.reshape(ph, pw, 3)[:h, :w]


def degrade(rgb, condition, ffmpeg):
    """Apply one condition to a whole RGB photo; the output has the input's size."""
    if not condition:
        return rgb
    h, w = rgb.shape[:2]
    img = rgb
    scale = condition.get("scale", 1)
    if scale != 1:
        img = cv2.resize(img, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_AREA)
    if "sat" in condition:  # pull every pixel towards its own luma
        luma = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        img = np.clip(luma[..., None] + condition["sat"] * (img - luma[..., None]), 0, 255).round().astype(np.uint8)
    if "jpeg" in condition:
        ok, buffer = cv2.imencode(".jpg", np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, condition["jpeg"]])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)[..., ::-1]
    for crf in condition.get("h264", ()):
        img = h264(img, crf, ffmpeg)
    if scale != 1:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img)


def region_index(shape, size):
    """Bounding box and (for polygons) the filled mask of one VIA region, clipped to the photo."""
    w, h = size
    if shape["name"] == "rect":
        x, y = int(shape["x"]), int(shape["y"])
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + int(shape["width"])), min(h, y + int(shape["height"]))
        return (x0, y0, x1, y1), None
    xs, ys = shape["all_points_x"], shape["all_points_y"]
    x0, y0 = max(0, min(xs)), max(0, min(ys))
    x1, y1 = min(w, max(xs) + 1), min(h, max(ys) + 1)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.stack([np.asarray(xs) - x0, np.asarray(ys) - y0], 1).astype(np.int32).reshape(-1, 1, 2)], 1)
    return (x0, y0, x1, y1), mask.astype(bool)


def region_pixels(arr, box, mask):
    x0, y0, x1, y1 = box
    crop = arr[y0:y1, x0:x1]
    return crop.reshape(-1, 3) if mask is None else crop[mask]


def load_split(args, split):
    meta = json.loads((args.data / split / f"{split}_via_final.json").read_bytes())
    regions, paths = {}, {}
    for rec in meta.get("_via_img_metadata", meta).values():
        regions[rec["filename"]] = rec["regions"]
        paths[rec["filename"]] = args.data / split / "images" / rec["filename"]
    return regions, paths


def score_rows(rows, regions, paths, features, ffmpeg, workers, max_pixels, width):
    """Feature vectors and colour stats for every (condition, region).

    color_features.features returns 31 zeros for a region under 5 pixels but 30 values otherwise; such a region
    gets 30 zeros here so that the batch keeps one width."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["filename"]].append((i, row))
    feats = [[None] * len(rows) for _ in CONDITIONS]
    colours = [[None] * len(rows) for _ in CONDITIONS]

    def one_photo(item):
        filename, views = item
        with Image.open(paths[filename]) as source:
            arr = np.asarray(source.convert("RGB"))
        size = (arr.shape[1], arr.shape[0])
        places = []
        for i, row in views:
            box, mask = region_index(regions[filename][int(row["region_index"])]["shape_attributes"], size)
            n = (box[2] - box[0]) * (box[3] - box[1]) if mask is None else int(mask.sum())
            keep = np.linspace(0, n - 1, max_pixels, dtype=int) if n > max_pixels else None
            places.append((i, box, mask, keep))
        for j, condition in enumerate(CONDITIONS.values()):
            changed = degrade(arr, condition, ffmpeg)
            for i, box, mask, keep in places:
                pixels = region_pixels(changed, box, mask)
                if keep is not None:
                    pixels = pixels[keep]
                f = features(pixels)
                feats[j][i] = f if len(f) == width else np.zeros(width)
                colours[j][i] = stats(pixels)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(one_photo, groups.items()), 1):
            if n % 100 == 0:
                print(f"{n}/{len(groups)} photos", flush=True)
    return feats, colours


def decide(scores, lo, hi):
    return np.where(scores >= hi, 0, np.where(scores < lo, 2, 1))  # index into DECISIONS


def summarize(rows, scores, colours, lo, hi):
    y = np.array([r["label"] == "ripe" for r in rows])
    base = decide(scores[0], lo, hi)
    records = []
    for j, name in enumerate(CONDITIONS):
        d = decide(scores[j], lo, hi)
        ripe_call, decided = d == 0, d != 1
        wrong = (ripe_call & ~y) | ((d == 2) & y)
        moves = np.zeros((3, 3), int)
        np.add.at(moves, (base[y], d[y]), 1)
        records.append(dict(
            condition=name, setting=CONDITIONS[name], regions=int(len(y)), ripe_labelled=int(y.sum()),
            ap=float(average_precision_score(y, scores[j])) if 0 < y.sum() < len(y) else None,
            hold_count=int((~decided).sum()), ripe_calls=int(ripe_call.sum()),
            ripe_precision=float(y[ripe_call].mean()) if ripe_call.any() else None,
            error_among_calls=float(wrong.sum() / max(1, decided.sum())),
            changed_rate=float((d != base).mean()),
            ripe_labelled_as={k: float((d[y] == n).mean()) if y.any() else None for n, k in enumerate(DECISIONS)},
            ripe_labelled_moves_from_clean={f"{a}→{b}": int(moves[m, n]) for m, a in enumerate(DECISIONS)
                                            for n, b in enumerate(DECISIONS) if moves[m, n] and m != n},
            ripe_labelled_score_median=float(np.median(scores[j][y])) if y.any() else None,
            colour_ripe_labelled=medians([colours[j][i] for i in np.flatnonzero(y)]),
            colour_unripe_labelled=medians([colours[j][i] for i in np.flatnonzero(~y)])))
    return records


def font(size):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def example_sheet(rows, regions, paths, scores, lo, hi, ffmpeg, out):
    """Ripe-labelled regions called 익음 on the clean photo, with the largest score drop under FOCUS."""
    names = list(CONDITIONS)
    j_focus = names.index(FOCUS)
    base = decide(scores[0], lo, hi)
    candidates = [i for i, r in enumerate(rows) if r["label"] == "ripe" and base[i] == 0]
    picks = sorted(candidates, key=lambda i: scores[0][i] - scores[j_focus][i], reverse=True)[:6]
    if not picks:
        return []
    cell, pad, head = 180, 12, 30
    sheet = Image.new("RGB", (len(SHEET) * (cell + pad) + pad + 150, len(picks) * (cell + 46) + head + pad), "white")
    draw = ImageDraw.Draw(sheet)
    small, label = font(14), font(15)
    for c, name in enumerate(SHEET):
        draw.text((150 + pad + c * (cell + pad), 8), name, font=label, fill=(20, 40, 28))
    for r, i in enumerate(picks):
        row = rows[i]
        with Image.open(paths[row["filename"]]) as source:
            arr = np.asarray(source.convert("RGB"))
        box, mask = region_index(regions[row["filename"]][int(row["region_index"])]["shape_attributes"], (arr.shape[1], arr.shape[0]))
        top = head + r * (cell + 46)
        draw.text((pad, top + 4), f"{row['filename']}\n영역 {row['region_index']} · 사과 {row['apple_id']}\n라벨: 익음", font=small, fill=(60, 60, 60))
        for c, name in enumerate(SHEET):
            changed = degrade(arr, CONDITIONS[name], ffmpeg)
            x0, y0, x1, y1 = box
            m = max(x1 - x0, y1 - y0) // 4
            crop = changed[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            tile = Image.fromarray(crop).resize((cell, cell), Image.Resampling.LANCZOS)
            x = 150 + pad + c * (cell + pad)
            sheet.paste(tile, (x, top))
            s = scores[names.index(name)][i]
            call = DECISIONS[decide(np.array([s]), lo, hi)[0]]
            colour = (200, 50, 45) if call == "익음" else (154, 106, 0) if call == "보류" else (30, 130, 60)
            draw.text((x, top + cell + 4), f"{call} · 점수 {s:.2f}", font=label, fill=colour)
    sheet.save(out)
    return [dict(filename=rows[i]["filename"], region_index=rows[i]["region_index"], apple_id=rows[i]["apple_id"],
                 clean=float(scores[0][i]), focus=float(scores[j_focus][i])) for i in picks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(os.environ.get("APPLE_VISION_ROOT", Path(__file__).resolve().parents[3])))
    parser.add_argument("--data", type=Path, default=Path("D:/Apple-harvest-data/ripeness"))
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-pixels", type=int, default=4096)
    parser.add_argument("--unripe", type=float, default=0.54)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N photos (quick check)")
    args = parser.parse_args()
    if args.workers < 1 or args.max_pixels < 5:
        parser.error("--workers must be positive and --max-pixels at least 5")
    ffmpeg = shutil.which(args.ffmpeg) or (args.ffmpeg if Path(args.ffmpeg).is_file() else None)
    if ffmpeg is None:
        parser.error(f"ffmpeg not found ({args.ffmpeg}); install it or pass --ffmpeg <path to ffmpeg.exe>")

    base = args.repo / "haerin/2026-11-16/익음도보강"
    sys.path.insert(0, str(base))
    from color_features import VERSION, features
    with (base / "weights/ripeness_color_boosting.pkl").open("rb") as stream:
        artifact = pickle.load(stream)
    if artifact["version"] != VERSION:
        raise ValueError("Incompatible feature version")
    model = artifact["model"]
    high = json.loads((base / "results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]["color_boosting"]
    if not 0 <= args.unripe < high <= 1:
        raise ValueError("Invalid thresholds")

    rows = [r for r in read_csv(base / "cache/index.csv") if r["cover_percent"] == "0" and r["split"] == args.split]
    regions, paths = load_split(args, args.split)
    if args.limit:
        keep = sorted({r["filename"] for r in rows})[:args.limit]
        rows = [r for r in rows if r["filename"] in set(keep)]
    print(f"{len(rows)} regions in {len({r['filename'] for r in rows})} photos, {len(CONDITIONS)} conditions", flush=True)
    cv2.setNumThreads(1)
    width = model.n_features_in_
    feats, colours = score_rows(rows, regions, paths, features, ffmpeg, args.workers, args.max_pixels, width)
    scores = np.stack([model.predict_proba(np.asarray(f, float).reshape(-1, width))[:, 1] for f in feats])

    records = summarize(rows, scores, colours, args.unripe, high)
    args.out.mkdir(parents=True, exist_ok=True)
    examples = example_sheet(rows, regions, paths, scores, args.unripe, high, ffmpeg, args.out / "영상압축_예시.png")
    version = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    result = dict(model="ripeness_color_boosting.pkl", ripe_at_or_above=high, unripe_below=args.unripe, split=args.split,
                  photos=len({r["filename"] for r in rows}), limit=args.limit or None, max_pixels_per_region=args.max_pixels,
                  ffmpeg=version, conditions=records, examples=examples,
                  colour_keys=dict(red_share="빨강 ±20°, 채도 ≥ 0.25 (모델의 첫 특징)", red_share_loose="빨강 ±20°, 채도 ≥ 0.15",
                                   faded_red_share="빨강 ±20°, 채도 0.15~0.25: 모델이 빨강으로 세지 않는 바랜 빨강",
                                   saturation="평균 채도", brightness="평균 밝기"),
                  note="H.264 is one intra frame per photo (libx264, yuv420p, BT.601 range of ffmpeg's rawvideo conversion); "
                       "real video with inter frames usually loses more at the same CRF. Scale conditions downsample with "
                       "INTER_AREA, apply the rest, then upsample with INTER_LINEAR so the labelled regions stay in place.")
    (args.out / "영상압축_결과.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out / "영상압축_조건별.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["condition", "ap", "hold_count", "ripe_calls", "ripe_precision", "changed_rate",
                  *[f"ripe_labelled_{k}" for k in DECISIONS], "ripe_labelled_score_median",
                  *[f"ripe_{k}" for k in KEYS], *[f"unripe_{k}" for k in KEYS]]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow(dict(condition=r["condition"], ap=r["ap"], hold_count=r["hold_count"], ripe_calls=r["ripe_calls"],
                                 ripe_precision=r["ripe_precision"], changed_rate=r["changed_rate"],
                                 **{f"ripe_labelled_{k}": v for k, v in r["ripe_labelled_as"].items()},
                                 ripe_labelled_score_median=r["ripe_labelled_score_median"],
                                 **{f"ripe_{k}": v for k, v in r["colour_ripe_labelled"].items()},
                                 **{f"unripe_{k}": v for k, v in r["colour_unripe_labelled"].items()}))
    with (args.out / "영상압축_영역별.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "region_index", "apple_id", "label", *[f"score|{c}" for c in CONDITIONS],
                         *[f"red_share|{c}" for c in CONDITIONS]])
        for i, r in enumerate(rows):
            writer.writerow([r["filename"], r["region_index"], r["apple_id"], r["label"], *[f"{scores[j][i]:.4f}" for j in range(len(CONDITIONS))],
                             *[f"{colours[j][i]['red_share']:.4f}" for j in range(len(CONDITIONS))]])
    for r in records:
        share = r["ripe_labelled_as"]
        print(f"{r['condition']:<34} 익음라벨 → 익음 {share['익음']:.1%} · 보류 {share['보류']:.1%} · 미숙 {share['미숙']:.1%}"
              f" | 빨강 {r['colour_ripe_labelled']['red_share']:.2f} · 바랜 빨강 {r['colour_ripe_labelled']['faded_red_share']:.2f}"
              f" · 채도 {r['colour_ripe_labelled']['saturation']:.2f}", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
