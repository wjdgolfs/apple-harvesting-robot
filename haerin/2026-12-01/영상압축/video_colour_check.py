"""Colour of the apples actually shown in the 13주차 videos, next to the photo dataset (analysis venv).

Reads exactly the detections shown in 2026-11-28/영상라벨 (사과별_지름_예상무게_영상.csv: source, frame, id) and
their SAM 2 outlines (cache/sam_outlines_<scene>.json in the 과수원_후처리 work folder), computes the colour
statistics of colour_stats.py and the colour model's score on those pixels, and puts the per-scene medians next to
the ripe- and unripe-labelled regions of evaluate_compression.py (영상압축_결과.json), clean and video-like.

How to read it (no ground truth in these clips, so this is a diagnosis, not an accuracy):
- deep red (red_share) low but red with lower saturation (red_share_loose, faded_red_share) high -> the red is
  there but washed out, which points at the video (the 'phone video' rows of the photo dataset look the same);
- red_share_loose also low -> the apples show little red at all: colouring (or ripeness), not the encoding.
The ripeness per apple is recomputed with the demo rule (median of the last 5 scores, then majority over frames)
and compared with the CSV, as a check that the same pixels were read.

    python video_colour_check.py --work "D:/Apple-harvest-data/13주차_실험/과수원_후처리"
Output (--out, default this folder): 영상_색진단.json, 영상_색진단_사과별.csv, 영상_색진단_<scene>.png
"""

import argparse
import csv
import json
import os
import pickle
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from colour_stats import KEYS, medians, stats  # noqa: E402

REFERENCE_ROWS = ("원본", "폰 영상 근사 (1/2 + CRF 30)", "메신저 재전송 근사 (1/2 + CRF 30 두 번)")
FONTS = ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
KO = {"익음": (200, 50, 45), "보류": (154, 106, 0), "미숙": (30, 130, 60)}


def font(size):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def read_frame(frames, scene, k):
    file = frames / scene / f"{k:04d}.png"
    bgr = cv2.imdecode(np.fromfile(str(file), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(file)
    return bgr[..., ::-1]


def outline_mask(contours, shape):
    mask = np.zeros(shape, np.uint8)
    for c in contours:
        cv2.fillPoly(mask, [np.asarray(c, np.int32).reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def demo_decisions(track_rows, lo, hi):
    """render_demo.color_labels: median of the scores of the last <= 5 frames (gap < 5), then majority."""
    history, calls = deque(maxlen=5), []
    for k, score in sorted(track_rows):
        history.append((k, score))
        median = np.median([s for t, s in history if k - t < 5])
        calls.append("익음" if median >= hi else "미숙" if median < lo else "보류")
    return Counter(calls).most_common(1)[0][0]


def contact_sheet(scene, apples, path, limit=12):
    """One crop per apple (its largest view), outline in the recomputed decision colour."""
    picks = sorted(apples.values(), key=lambda a: -a["best_area"])[:limit]
    if not picks:
        return
    cell, pad, cols = 170, 10, 4
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + 58) + pad + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 6), f"{scene} · 사과별 가장 크게 보인 프레임 · 윤곽 색 = 다시 계산한 익음도", font=font(15), fill=(20, 40, 28))
    small = font(13)
    for n, a in enumerate(picks):
        crop, mask = a["best_crop"], a["best_mask"]
        view = crop.copy()
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(view, cs, -1, KO[a["recomputed"]], 2)
        side = max(view.shape[:2])
        square = np.full((side, side, 3), 255, np.uint8)
        square[:view.shape[0], :view.shape[1]] = view
        x, y = pad + (n % cols) * (cell + pad), 30 + (n // cols) * (cell + 58)
        sheet.paste(Image.fromarray(square).resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
        m = a["median"]
        draw.text((x, y + cell + 3), f"#{a['id']} {a['recomputed']} · 점수 {a['score']:.2f}", font=small, fill=KO[a["recomputed"]])
        draw.text((x, y + cell + 21), f"빨강 {m['red_share']:.2f} · 바랜 {m['faded_red_share']:.2f}", font=small, fill=(60, 60, 60))
        draw.text((x, y + cell + 37), f"채도 {m['saturation']:.2f} · 밝기 {m['brightness']:.2f}", font=small, fill=(60, 60, 60))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(os.environ.get("APPLE_VISION_ROOT", Path(__file__).resolve().parents[3])))
    parser.add_argument("--work", type=Path, default=Path("D:/Apple-harvest-data/13주차_실험/과수원_후처리"),
                        help="folder with cache/sam_outlines_<scene>.json")
    parser.add_argument("--frames", type=Path, help="default: <work>/../검출재학습/frames")
    parser.add_argument("--csv", type=Path, help="default: <repo>/haerin/2026-11-28/영상라벨/사과별_지름_예상무게_영상.csv")
    parser.add_argument("--reference", type=Path, default=HERE / "영상압축_결과.json")
    parser.add_argument("--scenes", nargs="*", help="default: every source in the CSV")
    parser.add_argument("--unripe", type=float, default=0.54)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    frames = args.frames or args.work.parent / "검출재학습" / "frames"
    table = args.csv or args.repo / "haerin/2026-11-28/영상라벨/사과별_지름_예상무게_영상.csv"

    base = args.repo / "haerin/2026-11-16/익음도보강"
    sys.path.insert(0, str(base))
    from color_features import VERSION, features
    with (base / "weights/ripeness_color_boosting.pkl").open("rb") as stream:
        artifact = pickle.load(stream)
    if artifact["version"] != VERSION:
        raise ValueError("Incompatible feature version")
    model, width = artifact["model"], artifact["model"].n_features_in_
    high = json.loads((base / "results/error_types.json").read_text(encoding="utf-8"))["strict_ripe_threshold"]["color_boosting"]

    with table.open(encoding="utf-8-sig", newline="") as stream:
        shown = list(csv.DictReader(stream))
    scenes = args.scenes or sorted({r["source"] for r in shown})
    args.out.mkdir(parents=True, exist_ok=True)
    report, export = {}, []
    for scene in scenes:
        sam_file = args.work / "cache" / f"sam_outlines_{scene}.json"
        sam = json.loads(sam_file.read_text(encoding="utf-8"))
        rows = [r for r in shown if r["source"] == scene]
        by_frame = defaultdict(list)
        for r in rows:
            by_frame[int(r["frame"])].append(r)
        views, missing = defaultdict(list), 0
        apples = {}
        for k in sorted(by_frame):
            rgb = read_frame(frames, scene, k)
            for r in by_frame[k]:
                t = int(r["id"])
                key = f"{scene}/{k}/{t}"
                if key not in sam:
                    missing += 1
                    continue
                mask = outline_mask(sam[key], rgb.shape[:2])
                pixels = rgb[mask]
                if len(pixels) == 0:
                    missing += 1
                    continue
                f = features(pixels)
                f = f if len(f) == width else np.zeros(width)
                views[t].append(dict(frame=k, colour=stats(pixels), features=f, csv=r["ripeness"], area=int(mask.sum())))
                a = apples.setdefault(t, dict(id=t, best_area=-1))
                if mask.sum() > a["best_area"]:
                    ys, xs = np.nonzero(mask)
                    m = max(4, (xs.max() - xs.min()) // 5)
                    y0, y1 = max(0, ys.min() - m), min(rgb.shape[0], ys.max() + m + 1)
                    x0, x1 = max(0, xs.min() - m), min(rgb.shape[1], xs.max() + m + 1)
                    a.update(best_area=int(mask.sum()), best_crop=rgb[y0:y1, x0:x1].copy(), best_mask=mask[y0:y1, x0:x1])
        if not views:
            print(scene, "no outlines found", flush=True)
            continue
        flat = [(t, v) for t, vs in views.items() for v in vs]
        scores = model.predict_proba(np.stack([v["features"] for _, v in flat]))[:, 1]
        per_track = defaultdict(list)
        for (t, v), s in zip(flat, scores):
            v["score"] = float(s)
            per_track[t].append((v["frame"], float(s)))
        agree = 0
        for t, vs in views.items():
            a = apples[t]
            a["median"] = medians([v["colour"] for v in vs])
            a["score"] = float(np.median([v["score"] for v in vs]))
            a["recomputed"] = demo_decisions(per_track[t], args.unripe, high)
            a["csv"] = Counter(v["csv"] for v in vs).most_common(1)[0][0]
            agree += a["recomputed"] == a["csv"]
            export.append(dict(scene=scene, id=t, views=len(vs), csv_ripeness=a["csv"], recomputed_ripeness=a["recomputed"],
                               score_median=round(a["score"], 4), **{k: round(v, 4) for k, v in a["median"].items()}))
        report[scene] = dict(apples=len(views), views=len(flat), outlines_missing=missing,
                             ripeness_csv=dict(Counter(a["csv"] for a in apples.values() if "csv" in a)),
                             ripeness_recomputed=dict(Counter(a["recomputed"] for a in apples.values() if "recomputed" in a)),
                             recomputed_agrees_with_csv=f"{agree}/{len(views)}",
                             score_median=float(np.median([a["score"] for a in apples.values() if "score" in a])),
                             colour_median_over_apples=medians([a["median"] for a in apples.values() if "median" in a]))
        contact_sheet(scene, {t: a for t, a in apples.items() if "median" in a}, args.out / f"영상_색진단_{scene}.png")
        print(scene, report[scene]["ripeness_recomputed"], "agrees", report[scene]["recomputed_agrees_with_csv"], flush=True)

    reference = {}
    if args.reference.is_file():
        result = json.loads(args.reference.read_text(encoding="utf-8"))
        for r in result["conditions"]:
            if r["condition"] in REFERENCE_ROWS:
                reference[f"익음 라벨 · {r['condition']}"] = r["colour_ripe_labelled"]
                if r["condition"] == "원본":
                    reference["미숙 라벨 · 원본"] = r["colour_unripe_labelled"]
    else:
        print("No", args.reference.name, "- run evaluate_compression.py first for the photo reference rows", flush=True)

    (args.out / "영상_색진단.json").write_text(json.dumps(dict(
        thresholds=dict(ripe_at_or_above=high, unripe_below=args.unripe), scenes=report, photo_reference=reference,
        note="Videos have no ripeness ground truth. Colour medians: per apple over its shown frames, then over apples. "
             "Reference rows: Fuji-Ripeness-Size evaluation regions from evaluate_compression.py."), ensure_ascii=False, indent=2),
        encoding="utf-8")
    if export:
        with (args.out / "영상_색진단_사과별.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(export[0]))
            writer.writeheader()
            writer.writerows(export)
    print(f"\n{'':<44}" + "".join(f"{k:>17}" for k in KEYS))
    for scene, r in report.items():
        m = r["colour_median_over_apples"]
        print(f"{scene + ' (' + str(r['apples']) + '개)':<44}" + "".join(f"{m[k]:>17.3f}" for k in KEYS))
    for name, m in reference.items():
        print(f"{'사진 ' + name:<44}" + "".join(f"{m[k]:>17.3f}" for k in KEYS))
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
